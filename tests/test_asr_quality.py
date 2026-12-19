"""Tests for the ASR repeat/hallucination post-filter (stdlib unittest only).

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


def make_wav(samples, rate=16000):
    """Mono 16-bit PCM WAV bytes from int samples."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array.array("h", samples).tobytes())
    return buf.getvalue()


def tone(seconds, rate=16000):
    count = int(round(seconds * rate))
    return [int(8000 * math.sin(2 * math.pi * 440 * i / rate))
            for i in range(count)]


class _ServerModuleMixin:
    """Import server/server.py once per test class with isolated env."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls._env_patch = mock.patch.dict(os.environ, {
            "DATA_DIR": cls.tmpdir.name, "ATHAN_NO_DOTENV": "1"})
        cls._env_patch.start()
        os.environ.pop("DATABASE_URL", None)
        spec = importlib.util.spec_from_file_location(
            "athan_server_asr_quality_test", SERVER_DIR / "server.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        cwd = os.getcwd()
        os.chdir(ROOT)  # no .env is read from the worktree
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
        cls.server = module

    @classmethod
    def tearDownClass(cls):
        cls._env_patch.stop()
        cls.tmpdir.cleanup()


class AsrFilterTests(_ServerModuleMixin, unittest.TestCase):
    def _filter(self, text, enabled=True, **kwargs):
        env = {"ASR_REPEAT_FILTER": "1" if enabled else "0"}
        with mock.patch.dict(os.environ, env):
            return self.server._filter_asr_text(text, **kwargs)

    # ------------------------------------------------------ repeat loops
    def test_exact_repeat_loop_keeps_at_most_two(self):
        text = "Today we study waves. " * 6
        out = self._filter(text)
        self.assertEqual(out.count("Today we study waves."), 2)

    def test_near_duplicate_sentences_keep_the_first(self):
        first = "The teacher explains that light travels in straight lines."
        near = "The teacher explains that light travels in a straight line!"
        out = self._filter(f"{first} {near}")
        self.assertEqual(out, first)

    def test_short_repeats_are_not_near_duplicates(self):
        # "Yes." is legitimate twice; near-dup matching needs real length.
        self.assertEqual(self._filter("Yes. Yes."), "Yes. Yes.")

    def test_unpunctuated_token_loop_collapsed(self):
        # Raj often loops without punctuation; keep a real repetition once.
        self.assertEqual(self._filter("hello class " * 5),
                         "hello class hello class")
        self.assertEqual(self._filter("It was very very good."),
                         "It was very very good.")

    def test_real_content_preserved(self):
        text = ("Newton's second law says force equals mass times "
                "acceleration. For homework, read page five and answer "
                "questions one to three.")
        self.assertEqual(self._filter(text), text)

    # ------------------------------------------------------ boilerplate
    def test_english_boilerplate_only_piece_dropped(self):
        self.assertEqual(self._filter("Thank you for watching."), "")
        self.assertEqual(self._filter("Thanks for watching! Please subscribe."), "")

    def test_repeated_boilerplate_dropped_but_content_kept(self):
        out = self._filter("Open page five. Please subscribe. Please subscribe.")
        self.assertIn("Open page five.", out)
        self.assertNotIn("subscribe", out.lower())

    def test_single_boilerplate_after_content_kept(self):
        text = "We finish here. Thank you for watching."
        self.assertEqual(self._filter(text), text)

    def test_burmese_thanks_short_piece_dropped_only_when_repeated(self):
        text = "ကျေးဇူးတင်ပါတယ်။"
        seen = set()
        # The first short whole-piece thanks is kept (could be the teacher).
        self.assertEqual(self._filter(text, duration_sec=2.0, seen=seen), text)
        # The same text again in the same upload is a hallucination loop.
        self.assertEqual(self._filter(text, duration_sec=2.0, seen=seen), "")

    def test_burmese_thanks_long_piece_kept(self):
        text = "ကျေးဇူးတင်ပါတယ်။"
        seen = set()
        self.assertEqual(self._filter(text, duration_sec=8.0, seen=seen), text)
        self.assertEqual(self._filter(text, duration_sec=8.0, seen=seen), text)

    def test_burmese_thanks_with_real_content_kept(self):
        text = "Good work everyone. ကျေးဇူးတင်ပါတယ်။"
        out = self._filter(text, duration_sec=2.0, seen=set())
        self.assertIn("ကျေးဇူးတင်ပါတယ်", out)

    def test_burmese_thanks_without_seen_kept(self):
        text = "ကျေးဇူးတင်ပါတယ်။"
        self.assertEqual(self._filter(text, duration_sec=2.0), text)

    # ------------------------------------------------------ timestamps
    def test_timestamps_unchanged(self):
        text = "[01:02] Newton's laws. [01:30] Momentum is conserved."
        self.assertEqual(self._filter(text), text)

    def test_timestamp_only_line_kept(self):
        self.assertEqual(self._filter("[00:30]"), "[00:30]")

    def test_repeated_timestamped_line_keeps_markers(self):
        line = "Today we cover waves."
        text = f"[00:10] {line}\n[00:11] {line}\n[00:12] {line}"
        out = self._filter(text)
        for marker in ("[00:10]", "[00:11]", "[00:12]"):
            self.assertIn(marker, out)
        self.assertEqual(out.count(line), 2)

    # ------------------------------------------------------ disabled
    def test_filter_disabled_returns_text_unchanged(self):
        text = "Please subscribe. " * 5
        self.assertEqual(self._filter(text, enabled=False), text)

    def test_filter_enabled_is_default(self):
        text = "Open page five. " + "Today we study waves. " * 4
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASR_REPEAT_FILTER", None)
            out = self.server._filter_asr_text(text)
        self.assertIn("Open page five.", out)
        self.assertEqual(out.count("Today we study waves."), 2)


class TranscribeFilterIntegrationTests(_ServerModuleMixin, unittest.TestCase):
    """transcribe_via_asr applies the filter per piece and to the join."""

    def _run(self, wav, reply, env=None):
        calls = []

        def fake_request(asr, wav_bytes):
            calls.append(wav_bytes)
            return reply

        merged = {"ASR_URL": "http://asr.invalid", "ASR_VAD": "0",
                  "ASR_CONCURRENCY": "1", "ASR_REPEAT_FILTER": "1"}
        merged.update(env or {})
        with mock.patch.dict(os.environ, merged):
            with mock.patch.object(self.server, "_asr_request",
                                   side_effect=fake_request):
                return self.server.transcribe_via_asr(wav), calls

    def test_meta_reports_filtered_counts(self):
        result, calls = self._run(make_wav(tone(65.0)), ("hello class", None))
        self.assertEqual(len(calls), 3)
        # Three identical pieces join to three copies: the cross-piece pass
        # keeps two so no single piece's text disappears entirely.
        self.assertEqual(result["text"], "hello class hello class")
        self.assertEqual(result["filtered_lines"], 1)
        self.assertGreater(result["filtered_chars"], 0)
        for key in ("language", "seconds", "chunks", "audio_bytes",
                    "skipped_silence_sec"):
            self.assertIn(key, result)

    def test_boilerplate_only_pieces_removed(self):
        result, calls = self._run(make_wav(tone(65.0)),
                                  ("Thank you for watching.", None))
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["text"], "")
        self.assertEqual(result["filtered_lines"], 3)

    def test_filter_disabled_keeps_all_pieces(self):
        result, _calls = self._run(make_wav(tone(65.0)), ("hello class", None),
                                   env={"ASR_REPEAT_FILTER": "0"})
        self.assertEqual(result["text"], "hello class hello class hello class")
        self.assertEqual((result["filtered_chars"], result["filtered_lines"]),
                         (0, 0))


if __name__ == "__main__":
    unittest.main()
