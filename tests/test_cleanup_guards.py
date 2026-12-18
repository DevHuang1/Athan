"""Guards and routing for the optional local (Gemma 270M) transcript cleanup.

No network: http_json is mocked. The server module is imported by path with a
temporary DATA_DIR and no DATABASE_URL / .env, so no secrets are loaded and
nothing binds a port.
"""
import contextlib
import importlib.util
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = ROOT / "server" / "server.py"
_TMP = tempfile.TemporaryDirectory()


def _load_server():
    os.environ["DATA_DIR"] = _TMP.name
    os.environ.pop("DATABASE_URL", None)
    # Prevent _load_dotenv() from reading the repo-root .env into the process
    # env when tests run in a real checkout (the worktree has no .env).
    saved_no_dotenv = os.environ.get("ATHAN_NO_DOTENV")
    os.environ["ATHAN_NO_DOTENV"] = "1"
    old_cwd = os.getcwd()
    os.chdir(_TMP.name)
    try:
        spec = importlib.util.spec_from_file_location("athan_server_under_test", SERVER_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old_cwd)
        if saved_no_dotenv is None:
            os.environ.pop("ATHAN_NO_DOTENV", None)
        else:
            os.environ["ATHAN_NO_DOTENV"] = saved_no_dotenv
    return mod


srv = _load_server()

_MANAGED_ENV = (
    "LOCAL_CLEANUP_URL", "LOCAL_CLEANUP_MODEL", "LOCAL_CLEANUP_TIMEOUT",
    "LOCAL_CLEANUP_CHUNK_CHARS", "LOCAL_CLEANUP_ONLY",
    "LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_TIMEOUT",
    "TRANSCRIPT_CLEANUP", "TRANSCRIPT_CLEANUP_MAX_CHARS",
    "TRANSCRIPT_CLEANUP_CHUNK_CHARS", "LLM_MAX_RETRIES", "LLM_CONCURRENCY",
)


@contextlib.contextmanager
def cleanup_env(**values):
    """Set cleanup-related env vars for one test and restore the rest."""
    saved = {k: os.environ.get(k) for k in _MANAGED_ENV}
    try:
        for k in _MANAGED_ENV:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in values.items()})
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def session(text, **extra):
    return {"transcript_text": text, "subject": "Burmese", "title": "Lesson", **extra}


def chat_reply(text):
    return {"choices": [{"message": {"content": text}}]}


# Many distinct teaching sentences (no accidental loops in synthetic input).
_FRAGMENTS = (
    "ဒီနေ့ သင်ခန်းစာမှာ ဘာသာစကား အသစ်တွေ လေ့လာမယ်။",
    "ဆရာမ က စကားလုံးတွေ ရှင်းပြတယ်။",
    "ကျောင်းသား တွေ က မေးခွန်း မေးတယ်။",
    "မနေ့ က သင်တာ ကို ပြန်နွေးတယ်။",
    "အိမ်စာ ကို မနက်ဖြန် စစ်မယ်။",
    "ပြီးတော့ အတန်း ပြီးတယ်။",
)


def long_text(lines=3):
    out = []
    for i in range(lines):
        body = " ".join(_FRAGMENTS[i % len(_FRAGMENTS):] + _FRAGMENTS[:i % len(_FRAGMENTS)])
        out.append(f"[00:{i:02d}] {body} အခန်း {i + 1} ပြီးတယ်။")
    return "\n".join(out)


class ValidateLocalCleanupTest(unittest.TestCase):
    def test_valid_spacing_and_punctuation(self):
        # ASR wrote unspaced Burmese; the model only adds spaces/punctuation.
        original = ("[00:12] ဒီနေ့သင်ခန်းစာမှာကျွန်တော်တို့ဟာဘာသာစကားသင်တယ် "
                    "[00:30] ဆရာမကစကားလုံး၅ခုပြောတယ်")
        cleaned = ("[00:12] ဒီနေ့ သင်ခန်းစာမှာ ကျွန်တော်တို့ဟာ ဘာသာစကား သင်တယ်။ "
                   "[00:30] ဆရာမ က စကားလုံး ၅ ခု ပြောတယ်။")
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertTrue(ok, reason)

    def test_dropped_timestamp_rejected(self):
        original = "[00:12] ပထမ စာကြောင်း\n[00:30] ဒုတိယ စာကြောင်း"
        cleaned = "[00:12] ပထမ စာကြောင်း\nဒုတိယ စာကြောင်း"
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)
        self.assertIn("timestamp", reason)

    def test_changed_digit_rejected(self):
        original = "[00:05] ကျောင်းသား ၅ ယောက် ရှိတယ်"
        cleaned = "[00:05] ကျောင်းသား ၆ ယောက် ရှိတယ်"
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)
        self.assertIn("digit", reason)

    def test_ascii_digit_change_rejected(self):
        original = "[00:05] စာမျက်နှာ 12 မှာ ရှိတယ်"
        cleaned = "[00:05] စာမျက်နှာ 13 မှာ ရှိတယ်"
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)
        self.assertIn("digit", reason)

    def test_repeated_line_loop_rejected(self):
        original = long_text(3)
        junk = "ဟုတ်ကဲ့ နားလည်ပါတယ် ဆရာမ"
        cleaned = original + "\n" + "\n".join([junk] * 5)
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)

    def test_ngram_loop_rejected(self):
        original = long_text(3)
        cleaned = original + " " + ("ပြန်ပြောမယ် ထပ်ပြောမယ် " * 8)
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)

    def test_huge_truncation_rejected(self):
        original = long_text(3)
        cleaned = original[: len(original) // 3]
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)
        self.assertIn("length", reason)

    def test_invented_text_rejected(self):
        original = "[00:10] " + " ".join(_FRAGMENTS)
        cleaned = ("[00:10] " + "lorem ipsum dolor sit amet consectetur adipiscing elit "
                   "sed do eiusmod tempor incididunt ut labore et dolore magna aliqua")
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)
        self.assertIn("similarity", reason)

    def test_filler_removal_and_self_correction_accepted(self):
        original = "[00:20] အာ ကျွန်တော် ပြောတာ ဟာ ဒါ မဟုတ်ဘူး ဒါ မဟုတ်ဘူး ၄၂ ဖြစ်တယ်"
        cleaned = "[00:20] ကျွန်တော် ပြောတာ ဒါ မဟုတ်ဘူး ၄၂ ဖြစ်တယ်"
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertTrue(ok, reason)

    def test_mixed_english_kept(self):
        original = ("[00:01] So today we discuss overfitting in machine learning and "
                    "it happens when a model memorizes training data too well")
        cleaned = ("[00:01] So today we discuss overfitting in machine learning, and "
                   "it happens when a model memorizes training data too well.")
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertTrue(ok, reason)

    def test_empty_rejected(self):
        ok, reason = srv._validate_local_cleanup("some transcript text", "   ")
        self.assertFalse(ok)
        self.assertIn("empty", reason)

    def test_collapsed_lines_rejected(self):
        original = "[00:01] ပထမ စာကြောင်း\n[00:02] ဒုတိယ စာကြောင်း\n[00:03] တတိယ စာကြောင်း"
        cleaned = "[00:01] ပထမ စာကြောင်း [00:02] ဒုတိယ စာကြောင်း [00:03] တတိယ စာကြောင်း"
        ok, reason = srv._validate_local_cleanup(original, cleaned)
        self.assertFalse(ok)

    def test_chunk_mode_is_looser_on_length(self):
        # Over-split syllables joined back: content preserved, length shrinks
        # to ~0.55 -> below the overall 0.6 bound but above the chunk 0.5 one.
        body = "ကျွန်တော်တို့ဒီနေ့သင်ခန်းစာကိုလေ့လာမယ်"
        chunk = "[00:01] " + " ".join(body)
        cleaned = "[00:01] " + body
        ratio = len(cleaned) / len(chunk)
        self.assertGreaterEqual(ratio, 0.5)
        self.assertLess(ratio, 0.6)
        ok, reason = srv._validate_local_cleanup(chunk, cleaned, chunk_original=chunk)
        self.assertTrue(ok, reason)
        ok, _reason = srv._validate_local_cleanup(chunk, cleaned)
        self.assertFalse(ok, "overall mode should reject the same pair")


class LocalConfigTest(unittest.TestCase):
    def test_defaults(self):
        with cleanup_env():
            self.assertEqual(srv._local_cleanup_model(), "gemma-3-270m-burmese-fix")
            self.assertEqual(srv._local_cleanup_timeout(), 120)
            self.assertEqual(srv._local_cleanup_chunk_chars(), 3000)
            self.assertFalse(srv._local_cleanup_only())
            self.assertEqual(srv._local_cleanup_base(), "")

    def test_bounds_clamped(self):
        with cleanup_env(LOCAL_CLEANUP_TIMEOUT="1", LOCAL_CLEANUP_CHUNK_CHARS="10"):
            self.assertEqual(srv._local_cleanup_timeout(), 10)
            self.assertEqual(srv._local_cleanup_chunk_chars(), 500)
        with cleanup_env(LOCAL_CLEANUP_TIMEOUT="9999", LOCAL_CLEANUP_CHUNK_CHARS="99999"):
            self.assertEqual(srv._local_cleanup_timeout(), 600)
            self.assertEqual(srv._local_cleanup_chunk_chars(), 12000)
        with cleanup_env(LOCAL_CLEANUP_TIMEOUT="abc", LOCAL_CLEANUP_CHUNK_CHARS="abc"):
            self.assertEqual(srv._local_cleanup_timeout(), 120)
            self.assertEqual(srv._local_cleanup_chunk_chars(), 3000)

    def test_url_trailing_slash_removed(self):
        with cleanup_env(LOCAL_CLEANUP_URL="http://127.0.0.1:8081/v1/"):
            self.assertEqual(srv._local_cleanup_base(), "http://127.0.0.1:8081/v1")


class CleanTranscriptLocalTest(unittest.TestCase):
    LOCAL = "http://127.0.0.1:8081/v1"

    def test_local_runs_sequentially_and_returns_local_method(self):
        text = long_text(3)
        calls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120, retries=0):
            calls.append((url, payload, threading.current_thread().name))
            return chat_reply(payload["messages"][0]["content"])

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL, LOCAL_CLEANUP_CHUNK_CHARS="500"), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))

        self.assertEqual(cleaned, text)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["method"], "local-clean:gemma-3-270m-burmese-fix")
        self.assertEqual(meta["via"], "local")
        self.assertGreaterEqual(len(calls), 2, "chunk size 500 should split the text")
        self.assertEqual(meta["chunks"], len(calls))
        for url, payload, thread in calls:
            self.assertEqual(url, self.LOCAL + "/chat/completions")
            self.assertEqual(thread, "MainThread", "local chunks must run sequentially")
            self.assertEqual([m["role"] for m in payload["messages"]], ["user"])

    def test_local_success_without_llm_key(self):
        text = "[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု\n[00:20] ဆရာမ ရှင်းပြတယ်"

        def fake_http_json(url, payload=None, headers=None, timeout=120, retries=0):
            return chat_reply(payload["messages"][0]["content"])

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))
        self.assertEqual(cleaned, text)
        self.assertEqual(meta["status"], "ok")
        self.assertTrue(meta["method"].startswith("local-clean:"))

    def test_local_bad_output_falls_back_to_big_llm(self):
        text = "[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု\n[00:20] ဆရာမ ရှင်းပြတယ်"
        urls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120, retries=0):
            urls.append(url)
            if url.startswith(self.LOCAL):
                # Drop a timestamp: the local guard must reject this.
                return chat_reply("[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု\nဆရာမ ရှင်းပြတယ်")
            return chat_reply(text)  # big LLM path returns the transcript as-is

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL, LLM_API_KEY="test-key",
                         LLM_BASE_URL="https://llm.test/v1", LLM_MODEL="test-model"), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))

        self.assertEqual(cleaned, text)
        self.assertEqual(meta["method"], "llm-clean:test-model")
        self.assertEqual(meta["fallback_from"], "local")
        self.assertEqual(sum(1 for u in urls if u.startswith(self.LOCAL)), 2,
                         "one retry per rejected chunk")
        self.assertTrue(any(u.startswith("https://llm.test") for u in urls))

    def test_local_only_blocks_fallback(self):
        text = "[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု\n[00:20] ဆရာမ ရှင်းပြတယ်"
        urls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120, retries=0):
            urls.append(url)
            if url.startswith(self.LOCAL):
                return chat_reply("[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု\nဆရာမ ရှင်းပြတယ်")
            return chat_reply(text)

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL, LOCAL_CLEANUP_ONLY="1",
                         LLM_API_KEY="test-key", LLM_BASE_URL="https://llm.test/v1",
                         LLM_MODEL="test-model"), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))

        self.assertIsNone(cleaned)
        self.assertEqual(meta["status"], "error")
        self.assertIn("LOCAL_CLEANUP_ONLY", meta["detail"])
        self.assertFalse(any(u.startswith("https://llm.test") for u in urls))

    def test_local_failure_without_key_returns_error(self):
        text = "[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု"

        def fake_http_json(url, payload=None, headers=None, timeout=120, retries=0):
            return chat_reply("")

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))
        self.assertIsNone(cleaned)
        self.assertEqual(meta["status"], "error")
        self.assertIn("no LLM key", meta["detail"])

    def test_local_server_exception_returns_error_without_key(self):
        text = "[00:05] ဒီနေ့ သင်ခန်းစာ ၅ ခု"

        def fake_http_json(*a, **k):
            raise ConnectionError("connection refused")

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL), \
                mock.patch.object(srv, "http_json", side_effect=fake_http_json):
            cleaned, meta = srv.clean_transcript(session(text))
        self.assertIsNone(cleaned)
        self.assertEqual(meta["status"], "error")
        self.assertIn("local server error", meta["detail"])

    def test_no_local_url_and_no_key_is_unchanged(self):
        with cleanup_env():
            result = srv.clean_transcript(session("[00:01] anything"))
        self.assertEqual(result, (None, {"status": "skipped",
                                         "detail": "no LLM key — original transcript used"}))

    def test_transcript_cleanup_zero_disables_everything(self):
        def boom(*a, **k):
            raise AssertionError("http_json must not be called when disabled")

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL, LLM_API_KEY="test-key",
                         TRANSCRIPT_CLEANUP="0"), \
                mock.patch.object(srv, "http_json", side_effect=boom):
            cleaned, meta = srv.clean_transcript(session("[00:01] anything"))
        self.assertIsNone(cleaned)
        self.assertEqual(meta["status"], "disabled")

    def test_max_chars_cap_applies_to_local(self):
        def boom(*a, **k):
            raise AssertionError("http_json must not be called over the cap")

        with cleanup_env(LOCAL_CLEANUP_URL=self.LOCAL,
                         TRANSCRIPT_CLEANUP_MAX_CHARS="10"), \
                mock.patch.object(srv, "http_json", side_effect=boom):
            cleaned, meta = srv.clean_transcript(session("[00:01] a long transcript"))
        self.assertIsNone(cleaned)
        self.assertEqual(meta["status"], "skipped")
        self.assertIn("longer than", meta["detail"])


if __name__ == "__main__":
    unittest.main()
