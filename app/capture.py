"""Record a class period from the microphone as chunked 16 kHz WAV segments."""
import json
import math
import re
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "session"


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def list_devices() -> None:
    print(sd.query_devices())


def record_session(
    out_root: Path,
    duration_sec: int,
    segment_sec: int = 30,
    device=None,
    title: str = "",
    subject: str = "",
    class_group: str = "",
) -> Path:
    if isinstance(device, str) and device.strip().isdigit():
        device = int(device.strip())
    started = datetime.now()
    label = title or subject or "class"
    session_dir = out_root / f"{started.strftime('%Y-%m-%d_%H%M%S')}_{slugify(label)}"
    audio_dir = session_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=False)

    n_segments = math.ceil(duration_sec / segment_sec) if duration_sec else None
    print(f"Recording to {session_dir}")
    print(f"  duration={duration_sec or 'until Ctrl-C'}s  segment={segment_sec}s  "
          f"device={device if device is not None else 'system default'}  rate={SAMPLE_RATE}Hz")
    print("  Press Ctrl-C to stop early — recorded audio is kept either way.")

    segments = []
    idx = 0
    try:
        while n_segments is None or idx < n_segments:
            remaining = duration_sec - idx * segment_sec if duration_sec else segment_sec
            this_sec = min(segment_sec, remaining) if duration_sec else segment_sec
            rec = sd.rec(int(this_sec * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                         channels=CHANNELS, dtype="float32", device=device)
            sd.wait()
            name = f"segment_{idx:03d}.wav"
            path = audio_dir / name
            write_wav(path, rec[:, 0])
            dur = wav_duration_sec(path)
            segments.append({"file": name, "duration_sec": round(dur, 2)})
            elapsed = sum(s["duration_sec"] for s in segments)
            print(f"  saved {name} ({dur:.1f}s) — elapsed {elapsed:.0f}s"
                  + (f" / {duration_sec}s" if duration_sec else ""), flush=True)
            idx += 1
    except KeyboardInterrupt:
        sd.stop()
        print("\nStopped early — keeping what was recorded.")

    ended = datetime.now()
    meta = {
        "title": title or (f"{subject} class" if subject else f"Class {started.strftime('%Y-%m-%d %H:%M')}"),
        "subject": subject,
        "class_group": class_group,
        "started_at": started.isoformat(timespec="seconds"),
        "ended_at": ended.isoformat(timespec="seconds"),
        "target_duration_sec": duration_sec,
        "segment_sec": segment_sec,
        "sample_rate": SAMPLE_RATE,
        "device": str(device) if device is not None else "system default",
        "audio_segments": segments,
        "total_audio_sec": round(sum(s["duration_sec"] for s in segments), 2),
    }
    (session_dir / "session.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(segments)} segment(s) to {session_dir}")
    return session_dir
