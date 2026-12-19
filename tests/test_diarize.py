"""Optional pyannote diarization + speaker assignment (stdlib unittest only).

pyannote is faked in sys.modules: the real package is never needed.
"""
import contextlib
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# app.capture imports sounddevice at module import time; stub it when absent
# so app.transcribe can be imported without audio hardware/libraries.
try:
    import sounddevice  # noqa: F401
except Exception:
    _sd = types.ModuleType("sounddevice")
    _sd.query_devices = lambda *a, **k: None
    _sd.rec = lambda *a, **k: None
    _sd.wait = lambda *a, **k: None
    _sd.stop = lambda *a, **k: None
    sys.modules.setdefault("sounddevice", _sd)

from app import diarize, transcribe  # noqa: E402

_DIARIZE_ENV = ("ATHAN_DIARIZE", "HF_TOKEN", "HUGGINGFACE_TOKEN", "DIARIZE_MODEL")


@contextlib.contextmanager
def diarize_env(**values):
    """Set diarization env vars for one test, clearing the others."""
    saved = {k: os.environ.get(k) for k in _DIARIZE_ENV}
    try:
        for k in _DIARIZE_ENV:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in values.items()})
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _FakePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return self


def fake_pyannote_modules():
    pkg = types.ModuleType("pyannote")
    pkg.__path__ = []
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = _FakePipeline
    pkg.audio = audio
    return {"pyannote": pkg, "pyannote.audio": audio}


class AvailableTests(unittest.TestCase):
    def test_all_conditions_required(self):
        with mock.patch.dict(sys.modules, fake_pyannote_modules()):
            with diarize_env(ATHAN_DIARIZE="1", HF_TOKEN="tok"):
                self.assertTrue(diarize.available())
            with diarize_env(ATHAN_DIARIZE="1", HUGGINGFACE_TOKEN="tok"):
                self.assertTrue(diarize.available())
            with diarize_env(ATHAN_DIARIZE="1"):  # no token
                self.assertFalse(diarize.available())
            with diarize_env(HF_TOKEN="tok"):  # not enabled
                self.assertFalse(diarize.available())
            with diarize_env(ATHAN_DIARIZE="0", HF_TOKEN="tok"):
                self.assertFalse(diarize.available())

    def test_missing_pyannote_makes_it_unavailable(self):
        with diarize_env(ATHAN_DIARIZE="1", HF_TOKEN="tok"):
            with mock.patch.dict(sys.modules, {"pyannote": None, "pyannote.audio": None}):
                self.assertFalse(diarize.available())

    def test_model_id_env_override(self):
        with diarize_env():
            self.assertEqual(diarize.model_id(), diarize.DEFAULT_MODEL)
        with diarize_env(DIARIZE_MODEL="custom/model"):
            self.assertEqual(diarize.model_id(), "custom/model")


class DiarizeFileTests(unittest.TestCase):
    def test_off_raises_with_hint(self):
        with diarize_env():
            with self.assertRaises(RuntimeError) as ctx:
                diarize.diarize_file("missing.wav")
        self.assertIn("ATHAN_DIARIZE", str(ctx.exception))

    def test_missing_token_raises_with_hint(self):
        with diarize_env(ATHAN_DIARIZE="1"):
            with self.assertRaises(RuntimeError) as ctx:
                diarize.diarize_file("missing.wav")
        self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_missing_dependency_raises_with_hint(self):
        with diarize_env(ATHAN_DIARIZE="1", HF_TOKEN="tok"):
            with mock.patch.dict(sys.modules, {"pyannote": None, "pyannote.audio": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    diarize.diarize_file("missing.wav")
        self.assertIn("pyannote", str(ctx.exception))

    def test_parses_pipeline_turns(self):
        class Turn:
            def __init__(self, start, end):
                self.start, self.end = start, end

        class Annotation:
            def itertracks(self, yield_label=False):
                self.assert_yield = yield_label
                yield Turn(2.5, 4.0), None, "SPEAKER_01"
                yield Turn(0.0, 2.5), None, "SPEAKER_00"

        pipeline = mock.Mock()
        pipeline.return_value = Annotation()
        with diarize_env(ATHAN_DIARIZE="1", HF_TOKEN="tok"):
            with mock.patch.dict(sys.modules, fake_pyannote_modules()):
                with mock.patch.object(diarize, "_PIPELINE", pipeline):
                    with mock.patch.object(diarize, "_PIPELINE_MODEL", diarize.model_id()):
                        turns = diarize.diarize_file("lecture.wav", num_speakers=2)
        self.assertEqual(turns, [
            {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"},
            {"start": 2.5, "end": 4.0, "speaker": "SPEAKER_01"},
        ])
        pipeline.assert_called_once_with("lecture.wav", num_speakers=2)


class AssignSpeakersTests(unittest.TestCase):
    def test_dominant_overlap_wins(self):
        segments = [
            {"index": 0, "start_sec": 0.0, "duration_sec": 10.0, "text": "a"},
            {"index": 1, "start_sec": 10.0, "duration_sec": 5.0, "text": "b"},
            {"index": 2, "start_sec": 30.0, "duration_sec": 2.0, "text": "c"},
        ]
        turns = [
            {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
            {"start": 4.0, "end": 9.0, "speaker": "SPEAKER_01"},
            {"start": 9.5, "end": 12.0, "speaker": "SPEAKER_00"},
        ]
        out = diarize.assign_speakers(segments, turns)
        self.assertEqual([s["speaker"] for s in out],
                         ["SPEAKER_01", "SPEAKER_00", None])
        # Input segments are not mutated.
        self.assertNotIn("speaker", segments[0])

    def test_tie_prefers_earlier_turn(self):
        segments = [{"start_sec": 0.0, "duration_sec": 4.0}]
        turns = [{"start": 2.0, "end": 4.0, "speaker": "B"},
                 {"start": 0.0, "end": 2.0, "speaker": "A"}]
        self.assertEqual(diarize.assign_speakers(segments, turns)[0]["speaker"], "A")

    def test_empty_turns_assign_none(self):
        out = diarize.assign_speakers([{"start_sec": 0, "duration_sec": 3}], [])
        self.assertIsNone(out[0]["speaker"])


def write_wav(path, seconds=1.0, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))


class _FakeASRSession:
    text = "hello"
    language = "Burmese"

    def __init__(self, model=None):
        pass

    def transcribe(self, path):
        return types.SimpleNamespace(text=type(self).text,
                                     language=type(self).language)


def fake_mlx_module():
    mod = types.ModuleType("mlx_qwen3_asr")
    mod.Session = _FakeASRSession
    return mod


class TranscribeOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.wav = self.tmp / "segment_000.wav"
        write_wav(self.wav)
        self.out = self.tmp / "out"

    def tearDown(self):
        self._tmp.cleanup()

    def test_output_unchanged_when_diarization_unavailable(self):
        with mock.patch.dict(os.environ, {"ASR_VAD": "0"}):
            with mock.patch.object(transcribe.diarize, "available", return_value=False):
                with mock.patch.dict(sys.modules, {"mlx_qwen3_asr": fake_mlx_module()}):
                    payload = transcribe.transcribe_files(
                        Path("fake-model"), [self.wav], self.out)
        self.assertEqual((self.out / "transcript.txt").read_text(encoding="utf-8"),
                         "[00:00] hello\n")
        self.assertNotIn("speaker", payload["segments"][0])
        self.assertNotIn("diarization", payload)

    def test_speaker_prefix_when_diarization_runs(self):
        turns = [{"start": 0.0, "end": 0.8, "speaker": "SPEAKER_00"}]
        with mock.patch.dict(os.environ, {"ASR_VAD": "0"}):
            with mock.patch.object(transcribe.diarize, "available", return_value=True):
                with mock.patch.object(transcribe.diarize, "diarize_file",
                                       return_value=turns):
                    with mock.patch.dict(sys.modules,
                                         {"mlx_qwen3_asr": fake_mlx_module()}):
                        payload = transcribe.transcribe_files(
                            Path("fake-model"), [self.wav], self.out)
        self.assertEqual((self.out / "transcript.txt").read_text(encoding="utf-8"),
                         "[00:00] (SPEAKER_00) hello\n")
        self.assertEqual(payload["segments"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(payload["diarization"]["speakers"], ["SPEAKER_00"])


if __name__ == "__main__":
    unittest.main()
