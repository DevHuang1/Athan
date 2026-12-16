"""Transcribe a session's WAV segments (or a single WAV file) with local Raj MLX."""
import json
import time
from datetime import datetime
from pathlib import Path

from .capture import wav_duration_sec


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def collect_session_files(session_dir: Path):
    audio_dir = session_dir / "audio"
    if audio_dir.is_dir():
        return sorted(audio_dir.glob("*.wav"))
    return sorted(session_dir.glob("*.wav"))


def transcribe_files(model_dir: Path, files, out_dir: Path) -> dict:
    from mlx_qwen3_asr import Session

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading model from {model_dir} ...", flush=True)
    t0 = time.time()
    session = Session(model=str(model_dir))
    print(f"Model loaded in {time.time() - t0:.1f}s; transcribing {len(files)} file(s)...", flush=True)

    segments = []
    lines = []
    offset = 0.0
    t_start = time.time()
    for i, f in enumerate(files):
        dur = wav_duration_sec(f)
        t1 = time.time()
        result = session.transcribe(str(f))
        text = (result.text or "").strip()
        seg = {
            "index": i,
            "file": f.name,
            "start_sec": round(offset, 2),
            "duration_sec": round(dur, 2),
            "text": text,
            "language": result.language,
            "transcribe_seconds": round(time.time() - t1, 2),
        }
        segments.append(seg)
        if text:
            lines.append(f"[{fmt_ts(offset)}] {text}")
        print(f"  [{fmt_ts(offset)}] {f.name}: {text[:80]}", flush=True)
        offset += dur

    payload = {
        "model": str(model_dir),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_audio_sec": round(offset, 2),
        "transcribe_seconds": round(time.time() - t_start, 2),
        "segments": segments,
        "full_text": "\n".join(s["text"] for s in segments if s["text"]),
    }
    (out_dir / "transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'transcript.txt'} and transcript.json "
          f"({payload['transcribe_seconds']}s for {payload['total_audio_sec']}s audio)")
    return payload
