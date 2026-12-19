"""Pure-Python voice activity detection (VAD) and speech-aware WAV chunking.

Runs on the standard library alone: the Railway image ships python3 + psycopg
only, and `audioop` was removed in Python 3.13, so everything here uses
`wave`, `array` and `math` on 8/16/24/32-bit PCM WAV data.

The detector is an adaptive-energy VAD:

  * split the PCM into ~32 ms frames (512 samples at 16 kHz, the window
    Silero VAD documents for 16 kHz input) and compute each frame's RMS level
    on a decimated subset of samples (speech energy sits below ~2 kHz, so
    ~4 kHz analysis is plenty and keeps a 1-hour file fast in pure Python),
  * estimate the noise floor as a low percentile of frame energies,
  * mark frames above ``max(noise * ratio, absolute floor)`` as speech (the
    threshold is capped relative to the loud level so speech-dominant clips
    whose "noise floor" is really speech still register),
  * bridge short pauses, drop sub-word blips and pad the edges.

``split_wav_smart()`` then cuts the speech regions into <= ``max_sec`` pieces
at low-energy pause points, trims/skips pure silence, and never overlaps or
drops speech: the concatenated pieces cover every kept sample exactly once.

Knobs (arguments or environment, arguments win):

  ASR_VAD=0                    disable (callers check :func:`vad_enabled`)
  ASR_VAD_FRAME_MS=32         analysis frame length (32 ms = 512 samples @16k)
  ASR_VAD_NOISE_PERCENTILE=10  percentile used as the noise floor
  ASR_VAD_THRESHOLD=3.0        speech must be this many times the noise floor
  ASR_VAD_ABS_FLOOR=40         minimum speech RMS (16-bit scale)
  ASR_VAD_MIN_SILENCE_SEC=0.25 pauses shorter than this are bridged
  ASR_VAD_MIN_SPEECH_SEC=0.20 blips shorter than this are dropped
  ASR_VAD_PAD_SEC=0.15        silence kept around speech when trimming
  ASR_VAD_SEARCH_SEC=4.0      pause search window around a max_sec boundary
  ASR_VAD_JOIN_GAP_SEC=0.5    group speech regions across pauses up to this

Default tuning: Silero's published guidance for 16 kHz (512-sample windows,
a probability threshold around 0.5, ~100 ms min silence, ~30 ms speech pad,
~250 ms min speech) is the anchor, adapted for lecture audio and an
energy-based detector rather than a probability one:

  * frame 32 ms: exactly Silero's 512 samples at 16 kHz, finer boundaries
    than the old 25 ms and still cheap in pure Python;
  * min silence 0.25 s: Silero bridges 100 ms, but speakers pause 150-300 ms
    inside a sentence; bridging only sub-250 ms gaps avoids fragmenting a
    sentence into separate ASR pieces while still cutting at real pauses;
  * pad 0.15 s: 30 ms is enough to avoid clipping a word edge, but 150 ms
    keeps a little room tone so soft onsets/trailing syllables are not cut;
  * min speech 0.20 s: a single spoken word is longer than this, so shorter
    blips are clicks/noise rather than speech.
  ASR_VAD_THRESHOLD stays 3.0 (an energy ratio, not Silero's probability, so
  its number is not comparable) and the rest are unchanged.
"""
from __future__ import annotations

import array
import io
import math
import os
import sys
import wave

__all__ = ["VAD_DEFAULTS", "analyze_wav", "split_wav_smart", "vad_enabled"]

# Energy is estimated on samples decimated to about this rate. 4 kHz keeps
# the pure-Python frame loop cheap on 16/44.1/48 kHz input; VAD only needs
# the speech envelope, not the full bandwidth.
ANALYSIS_RATE = 4000

VAD_DEFAULTS = {
    "frame_ms": 32.0,
    "noise_percentile": 10.0,
    "threshold": 3.0,
    "abs_floor": 40.0,
    "min_silence_sec": 0.25,
    "min_speech_sec": 0.20,
    "pad_sec": 0.15,
    "search_sec": 4.0,
    "join_gap_sec": 0.5,
}

_ENV_NAMES = {
    "frame_ms": "ASR_VAD_FRAME_MS",
    "noise_percentile": "ASR_VAD_NOISE_PERCENTILE",
    "threshold": "ASR_VAD_THRESHOLD",
    "abs_floor": "ASR_VAD_ABS_FLOOR",
    "min_silence_sec": "ASR_VAD_MIN_SILENCE_SEC",
    "min_speech_sec": "ASR_VAD_MIN_SPEECH_SEC",
    "pad_sec": "ASR_VAD_PAD_SEC",
    "search_sec": "ASR_VAD_SEARCH_SEC",
    "join_gap_sec": "ASR_VAD_JOIN_GAP_SEC",
}

# Values outside these bounds are treated as typos / hostile input.
_CLAMPS = {
    "frame_ms": (10.0, 100.0),
    "noise_percentile": (0.0, 50.0),
    "threshold": (1.0, 100.0),
    "abs_floor": (0.0, 32768.0),
    "min_silence_sec": (0.0, 60.0),
    "min_speech_sec": (0.0, 60.0),
    "pad_sec": (0.0, 10.0),
    "search_sec": (0.0, 20.0),
    "join_gap_sec": (0.0, 60.0),
}


def vad_enabled() -> bool:
    """False when ASR_VAD is set to 0/false/no/off (old fixed splitting)."""
    raw = (os.environ.get("ASR_VAD") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return value


def _knobs(overrides=None):
    """Defaults <- environment <- explicit arguments, then sanity clamps."""
    knobs = {}
    for key, default in VAD_DEFAULTS.items():
        low, high = _CLAMPS[key]
        value = _env_float(_ENV_NAMES[key], default)
        knobs[key] = min(high, max(low, value))
    for key, value in (overrides or {}).items():
        if value is None or key not in knobs:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        low, high = _CLAMPS[key]
        if not math.isnan(value):
            knobs[key] = min(high, max(low, value))
    return knobs


# ------------------------------------------------------------------- WAV I/O
def _read_wav(wav_bytes):
    """(params, frames, rate, channels, sampwidth) for a PCM WAV."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError("compressed WAV is not supported")
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    return params, frames, params.framerate, params.nchannels, params.sampwidth


def _decode_block(block, sampwidth):
    """Return (raw sample values, factor to convert them to 16-bit units)."""
    if sampwidth == 1:  # 8-bit WAV is unsigned, centred on 128
        raw = array.array("B")
        raw.frombytes(block)
        return [v - 128 for v in raw], 256.0
    if sampwidth == 2:
        raw = array.array("h")
        raw.frombytes(block)
        if sys.byteorder == "big":
            raw.byteswap()
        return raw, 1.0
    if sampwidth == 4:
        raw = array.array("i")
        raw.frombytes(block)
        if sys.byteorder == "big":
            raw.byteswap()
        return raw, 1.0 / 65536.0
    if sampwidth == 3:  # rare; decode 24-bit little-endian signed samples
        vals = [int.from_bytes(block[i:i + 3], "little", signed=True)
                for i in range(0, len(block) - 2, 3)]
        return vals, 1.0 / 256.0
    raise ValueError(f"unsupported sample width: {sampwidth} bytes")


def _frame_rms(frames, sampwidth, channels, frame_samples, rate):
    """RMS per ~frame_samples frame, in 16-bit sample units.

    The PCM is decoded in short blocks (not all at once) so a 1-hour file
    does not keep a second full copy of the audio in memory, and each frame is
    decimated to ANALYSIS_RATE before the sum of squares.
    """
    bytes_per_sample = sampwidth * channels
    n_pcm_frames = len(frames) // bytes_per_sample
    n_frames = (n_pcm_frames + frame_samples - 1) // frame_samples
    decim = max(1, int(round(rate / float(ANALYSIS_RATE))))
    block_frames = max(1, int(round(rate * 5.0 / frame_samples)))  # ~5 s
    rms = [0.0] * n_frames
    frame_index = 0
    pos = 0
    while pos < n_pcm_frames:
        end = min(n_pcm_frames, pos + block_frames * frame_samples)
        block = frames[pos * bytes_per_sample:end * bytes_per_sample]
        vals, to16 = _decode_block(block, sampwidth)
        for start in range(0, end - pos, frame_samples):
            stop = min(start + frame_samples, end - pos)
            chunk = vals[start * channels:stop * channels]
            if decim > 1:
                chunk = chunk[::decim]
            count = len(chunk)
            if count:
                total = 0
                for value in chunk:
                    total += value * value
                rms[frame_index] = math.sqrt(total / count) * to16
            frame_index += 1
        pos = end
    return rms


# ----------------------------------------------------------------- detection
def _percentile(sorted_values, pct):
    if not sorted_values:
        return 0.0
    index = int(round((pct / 100.0) * (len(sorted_values) - 1)))
    index = max(0, min(index, len(sorted_values) - 1))
    return sorted_values[index]


def _runs(mask):
    """[(start, end), ...] of True runs in a boolean sequence."""
    runs = []
    start = None
    for index, flag in enumerate(mask):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _analyze(wav_bytes, knobs):
    """Frame analysis shared by analyze_wav() and split_wav_smart()."""
    params, frames, rate, channels, sampwidth = _read_wav(wav_bytes)
    bytes_per_sample = sampwidth * channels
    n_pcm_frames = len(frames) // bytes_per_sample
    duration = n_pcm_frames / float(rate) if rate else 0.0
    frame_samples = max(1, int(round(rate * knobs["frame_ms"] / 1000.0)))
    frame_sec = frame_samples / float(rate) if rate else 0.0
    rms = _frame_rms(frames, sampwidth, channels, frame_samples, rate)

    ordered = sorted(rms)
    noise = _percentile(ordered, knobs["noise_percentile"])
    loud = _percentile(ordered, 90.0)
    threshold = max(noise * knobs["threshold"], knobs["abs_floor"])
    if loud <= threshold:
        # The threshold would call everything silence: happens on clips that
        # are nearly all speech, where the "noise floor" percentile is really
        # speech. Keep it below the loud level instead.
        threshold = max(knobs["abs_floor"], loud * 0.5)

    mask = [value >= threshold for value in rms]
    runs = _runs(mask)

    min_silence_frames = int(round(knobs["min_silence_sec"] / frame_sec)) if frame_sec else 0
    min_speech_frames = max(1, int(round(knobs["min_speech_sec"] / frame_sec))) if frame_sec else 1

    merged = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= min_silence_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    speech_runs = [(s, e) for s, e in merged if e - s >= min_speech_frames]

    def run_sec(run):
        start, end = run
        first = start * frame_samples
        last = min(end * frame_samples, n_pcm_frames)
        return max(0.0, (last - first)) / float(rate) if rate else 0.0

    speech_sec = sum(run_sec(r) for r in speech_runs)

    pad_frames = int(round(knobs["pad_sec"] / frame_sec)) if frame_sec else 0
    n_frames = len(rms)
    keep_runs = []
    for start, end in speech_runs:
        start = max(0, start - pad_frames)
        end = min(n_frames, end + pad_frames)
        if keep_runs and start <= keep_runs[-1][1]:
            keep_runs[-1] = (keep_runs[-1][0], max(keep_runs[-1][1], end))
        else:
            keep_runs.append((start, end))

    kept_sec = sum(run_sec(r) for r in keep_runs)
    return {
        "params": params,
        "frames": frames,
        "rate": rate,
        "channels": channels,
        "sampwidth": sampwidth,
        "sample_width_bytes": bytes_per_sample,
        "n_pcm_frames": n_pcm_frames,
        "duration_sec": duration,
        "frame_samples": frame_samples,
        "frame_sec": frame_sec,
        "n_frames": n_frames,
        "rms": rms,
        "noise_rms": noise,
        "threshold_rms": threshold,
        "speech_runs": speech_runs,
        "speech_sec": min(speech_sec, duration),
        "keep_runs": keep_runs,
        "kept_sec": min(kept_sec, duration),
    }


def _silence_regions(keep_runs, n_frames):
    """Complement of the kept runs, as a list of frame ranges."""
    regions = []
    cursor = 0
    for start, end in keep_runs:
        if start > cursor:
            regions.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < n_frames:
        regions.append((cursor, n_frames))
    return regions


def analyze_wav(wav_bytes, **overrides):
    """Frame-level VAD result without producing WAV pieces.

    Returns has_speech plus duration/speech/silence seconds and the estimated
    noise/threshold levels. Used by the local MLX path to skip silent files.
    """
    knobs = _knobs(overrides)
    info = _analyze(wav_bytes, knobs)
    return {
        "has_speech": bool(info["speech_runs"]),
        "duration_sec": round(info["duration_sec"], 3),
        "speech_sec": round(info["speech_sec"], 3),
        "skipped_silence_sec": round(max(0.0, info["duration_sec"] - info["speech_sec"]), 3),
        "speech_regions": len(info["speech_runs"]),
        "noise_rms": round(info["noise_rms"], 2),
        "threshold_rms": round(info["threshold_rms"], 2),
        "frame_ms": round(info["frame_sec"] * 1000.0, 2),
        "params": {"rate": info["rate"], "channels": info["channels"],
                   "sampwidth": info["sampwidth"]},
    }


# ------------------------------------------------------------------ splitting
def _split_long(start, end, rms, max_frames, search_frames, min_piece_frames):
    """Cut one long keep run at low-energy frames near each max_sec boundary.

    Searches +/- search_frames around the boundary for the quietest frame (a
    pause if there is one, the energy minimum if speech is continuous), so a
    cut lands between words instead of mid-word. The intervening audio stays
    in the preceding piece: pieces are contiguous, never overlapping.
    """
    pieces = []
    while end - start > max_frames:
        target = start + max_frames
        low = max(start + min_piece_frames, target - search_frames)
        high = min(end - min_piece_frames, target + search_frames)
        if high <= low:
            cut = target
        else:
            # Quietest frame in the window, then the candidate closest to the
            # target among near-minimal ones: with uniform energy (continuous
            # speech) this falls back to the plain max_sec boundary instead of
            # a biased window edge.
            best = min(rms[low:high])
            tolerance = best * 1.10 + 1e-9
            candidates = [i for i in range(low, high) if rms[i] <= tolerance]
            cut = min(candidates, key=lambda i: (abs(i - target), rms[i]))
            if cut <= start:
                cut = target
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def split_wav_smart(wav_bytes, max_sec=30.0, **overrides):
    """Speech-aware replacement for fixed max_sec WAV slicing.

    Returns a metadata dict whose ``pieces`` key is a list of self-contained
    PCM WAV byte strings (original rate/channels/sample width, exact original
    samples). Silence-only audio returns zero pieces so callers can skip ASR.
    ``skipped_silence_sec`` is the audio intentionally left out, and
    ``duration_sec``/``speech_sec``/``kept_sec`` describe the result.
    """
    knobs = _knobs(overrides)
    info = _analyze(wav_bytes, knobs)
    frame_sec = info["frame_sec"]
    meta = {
        "pieces": [],
        "piece_spans": [],
        "duration_sec": round(info["duration_sec"], 3),
        "speech_sec": round(info["speech_sec"], 3),
        "kept_sec": 0.0,
        "skipped_silence_sec": round(info["duration_sec"], 3),
        "silent_regions_skipped": 1 if info["duration_sec"] > 0 else 0,
        "speech_regions": len(info["speech_runs"]),
        "noise_rms": round(info["noise_rms"], 2),
        "threshold_rms": round(info["threshold_rms"], 2),
        "frame_ms": round(frame_sec * 1000.0, 2),
        "params": {"rate": info["rate"], "channels": info["channels"],
                   "sampwidth": info["sampwidth"]},
    }
    if not info["speech_runs"] or not frame_sec:
        return meta

    max_frames = max(1, int(round(max_sec / frame_sec)))
    search_frames = int(round(knobs["search_sec"] / frame_sec))
    join_gap_frames = int(round(knobs["join_gap_sec"] / frame_sec))
    min_piece_frames = max(1, min(max_frames // 2,
                                 int(round(1.0 / frame_sec)) or 1))

    # Group nearby keep runs while the group fits in max_sec, then split any
    # group (or single run) longer than max_sec at pause minima.
    ranges = []
    group = None
    for start, end in info["keep_runs"]:
        if group is None:
            group = (start, end)
        elif start - group[1] <= join_gap_frames and end - group[0] <= max_frames:
            group = (group[0], end)
        else:
            ranges.extend(_split_long(group[0], group[1], info["rms"],
                                      max_frames, search_frames, min_piece_frames))
            group = (start, end)
    if group is not None:
        ranges.extend(_split_long(group[0], group[1], info["rms"],
                                  max_frames, search_frames, min_piece_frames))

    pieces = []
    spans = []
    kept_samples = 0
    for start, end in ranges:
        first = start * info["frame_samples"]
        last = min(end * info["frame_samples"], info["n_pcm_frames"])
        if last <= first:
            continue
        byte_start = first * info["sample_width_bytes"]
        byte_end = last * info["sample_width_bytes"]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams(info["params"])
            out.writeframes(info["frames"][byte_start:byte_end])
        pieces.append(buf.getvalue())
        spans.append({"start_sec": round(first / float(info["rate"]), 3),
                      "end_sec": round(last / float(info["rate"]), 3)})
        kept_samples += last - first

    kept_sec = kept_samples / float(info["rate"]) if info["rate"] else 0.0
    meta.update({
        "pieces": pieces,
        "piece_spans": spans,
        "kept_sec": round(min(kept_sec, info["duration_sec"]), 3),
        "skipped_silence_sec": round(max(0.0, info["duration_sec"] - kept_sec), 3),
        "silent_regions_skipped": len(_silence_regions(info["keep_runs"],
                                                      info["n_frames"])),
    })
    return meta
