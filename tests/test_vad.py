"""Tests for server/vad.py and its server integration (stdlib unittest only).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import array
import importlib.util
import io
import math
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
sys.path.insert(0, str(SERVER_DIR))

import vad  # noqa: E402  (after sys.path tweak)


# --------------------------------------------------------------- WAV helpers
def make_wav(samples, rate=16000, channels=1, sampwidth=2):
    """Build PCM WAV bytes from int samples (interleaved for channels > 1)."""
    if sampwidth == 2:
        data = array.array("h", samples).tobytes()
    elif sampwidth == 1:
        data = bytes((s + 128) & 0xFF for s in samples)
    else:
        raise ValueError("test helper supports 8/16-bit PCM")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(data)
    return buf.getvalue()


def tone(seconds, amp=8000, freq=440, rate=16000):
    count = int(round(seconds * rate))
    return [int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(count)]


def silence(seconds, rate=16000):
    return [0] * int(round(seconds * rate))


def wav_samples(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        raw = w.readframes(w.getnframes())
        params = w.getparams()
    if params.sampwidth != 2:
        raise ValueError("test helper supports 16-bit PCM")
    arr = array.array("h")
    arr.frombytes(raw)
    return list(arr)


def piece_samples(pieces):
    out = []
    for piece in pieces:
        out.extend(wav_samples(piece))
    return out


def abs_sum(samples):
    return sum(abs(s) for s in samples if s)


class VadSplitTests(unittest.TestCase):
    def test_defaults_follow_silero_guidance(self):
        # 32 ms frames = 512 samples at 16 kHz (Silero's 16 kHz window); the
        # other values are the conservative lecture-audio retune documented
        # in vad.py (0.25 s min silence, 0.15 s pad, 0.20 s min speech).
        self.assertEqual(vad.VAD_DEFAULTS["frame_ms"], 32.0)
        self.assertEqual(vad.VAD_DEFAULTS["min_silence_sec"], 0.25)
        self.assertEqual(vad.VAD_DEFAULTS["pad_sec"], 0.15)
        self.assertEqual(vad.VAD_DEFAULTS["min_speech_sec"], 0.20)
        self.assertEqual(vad.VAD_DEFAULTS["join_gap_sec"], 0.5)

    def test_all_silence_returns_no_pieces(self):
        wav = make_wav(silence(5))
        result = vad.split_wav_smart(wav)
        self.assertEqual(result["pieces"], [])
        self.assertEqual(result["piece_spans"], [])
        self.assertAlmostEqual(result["speech_sec"], 0.0)
        self.assertAlmostEqual(result["skipped_silence_sec"], 5.0, delta=0.1)
        self.assertFalse(vad.analyze_wav(wav)["has_speech"])

    def test_empty_wav_returns_no_pieces(self):
        result = vad.split_wav_smart(make_wav([]))
        self.assertEqual(result["pieces"], [])

    def test_bursts_kept_and_silence_dropped(self):
        samples = []
        bursts = [(1.0, 1.5), (4.0, 4.5), (8.0, 8.5)]  # 0.5 s each
        for start, end in bursts:
            samples += silence(start - len(samples) / 16000.0)
            samples += tone(end - start)
        samples += silence(10.0 - len(samples) / 16000.0)
        wav = make_wav(samples)

        result = vad.split_wav_smart(wav, max_sec=30)
        self.assertTrue(result["pieces"])
        self.assertAlmostEqual(result["speech_sec"], 1.5, delta=0.1)
        self.assertLess(result["kept_sec"], 5.0)  # silence was dropped

        # No speech sample lost or duplicated: the absolute energy of the
        # concatenated pieces equals the original speech energy (padding is
        # zero, silence contributes nothing).
        self.assertEqual(abs_sum(piece_samples(result["pieces"])), abs_sum(samples))

        # Every burst is inside some kept span.
        spans = [(s["start_sec"], s["end_sec"]) for s in result["piece_spans"]]
        for start, end in bursts:
            mid = (start + end) / 2.0
            self.assertTrue(any(a <= mid <= b for a, b in spans),
                            f"burst at {mid}s not covered by {spans}")

    def test_continuous_speech_splits_at_pause_without_loss(self):
        rate = 16000
        samples = tone(70.0)
        pause_start, pause_end = 29.7, 29.95
        for i in range(int(pause_start * rate), int(pause_end * rate)):
            samples[i] = 0
        wav = make_wav(samples)

        result = vad.split_wav_smart(wav, max_sec=30)
        self.assertGreaterEqual(len(result["pieces"]), 3)

        # Every sample is covered exactly once, in order.
        self.assertEqual(piece_samples(result["pieces"]), samples)

        spans = [(s["start_sec"], s["end_sec"]) for s in result["piece_spans"]]
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertAlmostEqual(end, start, places=3)  # contiguous, no overlap
        # The first boundary snapped to the pause instead of a hard 30 s cut.
        self.assertGreaterEqual(spans[0][1], pause_start - 0.05)
        self.assertLessEqual(spans[0][1], pause_end + 0.05)
        # Pause snapping may overshoot max_sec, but only by the search window.
        for start, end in spans:
            self.assertLessEqual(end - start, 30 + vad.VAD_DEFAULTS["search_sec"] + 0.1)

    def test_continuous_speech_without_pause_still_capped(self):
        wav = make_wav(tone(65.0))
        result = vad.split_wav_smart(wav, max_sec=30)
        spans = [(s["start_sec"], s["end_sec"]) for s in result["piece_spans"]]
        self.assertEqual(len(spans), 3)
        self.assertAlmostEqual(spans[0][0], 0.0)
        self.assertAlmostEqual(spans[-1][1], 65.0, delta=0.05)
        for start, end in spans:
            self.assertLessEqual(end - start, 30.0 + 0.05)
        self.assertEqual(piece_samples(result["pieces"]), tone(65.0))

    def test_stereo_params_preserved(self):
        left = tone(3.0)
        interleaved = [v for pair in zip(left, left) for v in pair]
        wav = make_wav(interleaved, channels=2, rate=22050)
        result = vad.split_wav_smart(wav)
        self.assertTrue(result["pieces"])
        with wave.open(io.BytesIO(result["pieces"][0])) as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()),
                             (2, 22050, 2))
        self.assertEqual(piece_samples(result["pieces"]), interleaved)

    def test_env_knobs(self):
        wav = make_wav(tone(2.0))
        with mock.patch.dict(os.environ, {"ASR_VAD_THRESHOLD": "10",
                                         "ASR_VAD_MIN_SILENCE_SEC": "0.5"}):
            knobs = vad._knobs({})
        self.assertEqual(knobs["threshold"], 10.0)
        self.assertEqual(knobs["min_silence_sec"], 0.5)
        # Arguments win over the environment.
        knobs = vad._knobs({"threshold": 2.0})
        self.assertEqual(knobs["threshold"], 2.0)
        # Bad values fall back to the default instead of crashing.
        with mock.patch.dict(os.environ, {"ASR_VAD_THRESHOLD": "nope"}):
            self.assertEqual(vad._knobs({})["threshold"], vad.VAD_DEFAULTS["threshold"])


class ServerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls._env_patch = mock.patch.dict(os.environ, {"DATA_DIR": cls.tmpdir.name})
        cls._env_patch.start()
        os.environ.pop("DATABASE_URL", None)
        spec = importlib.util.spec_from_file_location(
            "athan_server_vad_test", SERVER_DIR / "server.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        cwd = os.getcwd()
        os.chdir(ROOT)  # no .env in the worktree: _load_dotenv() stays a no-op
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
        cls.server = module

    @classmethod
    def tearDownClass(cls):
        cls._env_patch.stop()
        cls.tmpdir.cleanup()

    def _run(self, wav, env, reply=("hello", "Burmese")):
        calls = []

        def fake_request(asr, wav_bytes):
            calls.append(wav_bytes)
            return reply

        with mock.patch.dict(os.environ, env):
            with mock.patch.object(self.server, "_asr_request", side_effect=fake_request):
                result = self.server.transcribe_via_asr(wav)
        return result, calls

    def test_vad_module_imported(self):
        self.assertIsNotNone(self.server.vad)

    def test_silent_audio_skips_asr(self):
        wav = make_wav(silence(8))
        result, calls = self._run(wav, {"ASR_URL": "http://asr.invalid", "ASR_VAD": "1"})
        self.assertEqual(calls, [])
        self.assertEqual(result["text"], "")
        self.assertIsNone(result["language"])
        self.assertEqual(result["chunks"], 0)
        self.assertEqual(result["audio_bytes"], len(wav))
        self.assertGreater(result["skipped_silence_sec"], 7.0)

    def test_speech_audio_calls_asr(self):
        wav = make_wav(tone(8.0))
        result, calls = self._run(wav, {"ASR_URL": "http://asr.invalid", "ASR_VAD": "1"})
        self.assertTrue(calls)
        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["language"], "Burmese")
        self.assertEqual(result["chunks"], len(calls))

    def test_asr_vad_zero_matches_legacy_split(self):
        wav = make_wav(tone(65.0))
        legacy = self.server._split_wav(wav)
        self.assertEqual(len(legacy), 3)
        _result, calls = self._run(wav, {"ASR_URL": "http://asr.invalid", "ASR_VAD": "0"})
        self.assertEqual(calls, legacy)

    def test_missing_asr_url_still_errors_for_silence(self):
        wav = make_wav(silence(3))
        with mock.patch.dict(os.environ, {"ASR_URL": "", "ASR_VAD": "1"}):
            with self.assertRaises(RuntimeError):
                self.server.transcribe_via_asr(wav)


if __name__ == "__main__":
    unittest.main()
