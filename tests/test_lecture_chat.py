"""Tests for lecture chat: tokenizer, BM25 retrieval, grounded answers and
the POST /api/chat endpoint (stdlib unittest only; no Postgres, no LLM).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import lecture_chat  # noqa: E402  (after sys.path tweak)

_ENV_KEYS = ("DATA_DIR", "DATABASE_URL", "API_TOKEN", "UI_PATH",
             "LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


def load_server_module(name, tmpdir):
    """Import server/server.py with isolated env (no .env, SQLite in tmpdir)."""
    saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    saved_cwd = os.getcwd()
    saved_no_dotenv = os.environ.get("ATHAN_NO_DOTENV")
    try:
        os.environ["DATA_DIR"] = str(tmpdir)
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""
        os.environ.pop("UI_PATH", None)
        os.environ["ATHAN_NO_DOTENV"] = "1"
        os.chdir(tmpdir)  # never read a developer's .env into the test env
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "server" / "server.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        os.chdir(saved_cwd)
        if saved_no_dotenv is None:
            os.environ.pop("ATHAN_NO_DOTENV", None)
        else:
            os.environ["ATHAN_NO_DOTENV"] = saved_no_dotenv
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def session(sid, title, transcript="", structured=None, subject=""):
    return {"id": sid, "title": title, "subject": subject,
            "transcript_text": transcript,
            "structured": structured if structured is not None else {}}


class TokenizerTests(unittest.TestCase):
    def test_burmese_splits_into_base_plus_marks_clusters(self):
        self.assertEqual(lecture_chat.tokenize("ကျောင်းမှာ"),
                         ["ကျော", "င်း", "မှာ"])
        # Virama stacks stay one cluster (မန္တလေး -> မ, န္တ, လေး).
        self.assertEqual(lecture_chat.tokenize("မန္တလေး"),
                         ["မ", "န္တ", "လေး"])

    def test_mixed_burmese_and_english_lowercases_ascii(self):
        self.assertEqual(
            lecture_chat.tokenize("Python သင်ခန်းစာ 101"),
            ["python", "သ", "င်", "ခ", "န်း", "စာ", "101"])

    def test_punctuation_dropped_and_empty_text(self):
        self.assertEqual(lecture_chat.tokenize("Hello, world! 42."),
                         ["hello", "world", "42"])
        self.assertEqual(lecture_chat.tokenize(""), [])
        self.assertEqual(lecture_chat.tokenize(None), [])


class BuildDocumentsTests(unittest.TestCase):
    def test_transcript_lines_split_on_timestamp_markers(self):
        sess = session("s1", "Bio", "[00:30] first point\n"
                                  "[01:05] second point\n"
                                  "continued words")
        docs = lecture_chat.build_documents(sess)
        self.assertEqual([d["ts"] for d in docs], ["00:30", "01:05"])
        self.assertEqual(docs[0]["text"], "first point")
        # A line without a marker continues the previous document.
        self.assertEqual(docs[1]["text"], "second point continued words")
        self.assertEqual(docs[0]["session_id"], "s1")
        self.assertEqual(docs[0]["title"], "Bio")

    def test_transcript_without_markers_has_no_ts(self):
        docs = lecture_chat.build_documents(session("s1", "T", "plain text line"))
        self.assertEqual(len(docs), 1)
        self.assertIsNone(docs[0]["ts"])

    def test_structured_sections_and_vocabulary(self):
        structured = {
            "sections": [{"heading": "Concepts",
                          "items": ["[02:10] gradient descent", "no timestamp here"]}],
            "vocabulary": [{"term": "gradient", "note": "အစောင်း"}],
        }
        docs = lecture_chat.build_documents(session("s1", "ML", structured=structured))
        self.assertEqual(docs[0]["ts"], "02:10")
        self.assertEqual(docs[0]["text"], "gradient descent")
        self.assertIsNone(docs[1]["ts"])
        self.assertEqual(docs[2]["text"], "gradient: အစောင်း")
        self.assertIsNone(docs[2]["ts"])

    def test_raw_structured_json_string_is_accepted(self):
        sess = session("s1", "T")
        sess["structured"] = None
        sess["structured_json"] = json.dumps(
            {"sections": [{"heading": "H", "items": ["[00:05] from raw json"]}]})
        docs = lecture_chat.build_documents(sess)
        self.assertEqual((docs[0]["ts"], docs[0]["text"]),
                         ("00:05", "from raw json"))

    def test_empty_session(self):
        self.assertEqual(lecture_chat.build_documents({}), [])
        self.assertEqual(lecture_chat.build_documents(None), [])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.sessions = [
            session("bio", "Biology",
                    "[00:30] Photosynthesis converts light energy into sugar.\n"
                    "[01:20] Chlorophyll absorbs light in the chloroplast."),
            session("phys", "Physics",
                    "[00:10] Newton's second law is force equals mass times acceleration."),
            session("mm", "မြန်မာစာ",
                    "[00:15] ကျောင်းမှာ သင်ခန်းစာ ဖတ်တယ်။"),
        ]

    def test_relevant_document_ranks_first(self):
        hits = lecture_chat.search("photosynthesis", self.sessions)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["session_id"], "bio")
        self.assertIn("Photosynthesis", hits[0]["text"])
        self.assertGreater(hits[0]["score"], 0)

    def test_burmese_query_matches_burmese_lecture(self):
        hits = lecture_chat.search("ကျောင်းမှာ", self.sessions)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["session_id"], "mm")

    def test_dedupe_identical_text_within_a_session(self):
        sess = session("s1", "T", "[00:10] gradient descent updates weights")
        sess["structured"] = {"sections": [
            {"heading": "H", "items": ["[00:10] gradient descent updates weights"]}]}
        hits = lecture_chat.search("gradient descent", [sess])
        self.assertEqual(len(hits), 1)

    def test_results_are_capped_by_limit(self):
        lines = "\n".join(f"[00:{i:02d}] alpha point number {i}" for i in range(10))
        hits = lecture_chat.search("alpha", [session("s1", "T", lines)], limit=3)
        self.assertEqual(len(hits), 3)

    def test_empty_question_or_sessions(self):
        self.assertEqual(lecture_chat.search("", self.sessions), [])
        self.assertEqual(lecture_chat.search("photosynthesis", []), [])
        self.assertEqual(lecture_chat.search("photosynthesis", None), [])


def hit(text, ts="01:20", title="Biology", sid="bio", score=2.0):
    return {"session_id": sid, "title": title, "subject": "Science",
            "ts": ts, "text": text, "score": score, "id": "d1"}


class AnswerTests(unittest.TestCase):
    def test_declines_without_token_overlap(self):
        result = lecture_chat.answer("quantum entanglement",
                                     [hit("cooking rice with water")])
        self.assertTrue(result["declined"])
        self.assertEqual(result["answer"], lecture_chat.DECLINE_TEXT)
        self.assertEqual(result["citations"], [])

    def test_declines_when_best_score_is_too_low(self):
        result = lecture_chat.answer("chlorophyll", [hit("chlorophyll", score=0.01)])
        self.assertTrue(result["declined"])

    def test_declines_on_empty_input(self):
        self.assertTrue(lecture_chat.answer("", [])["declined"])
        self.assertTrue(lecture_chat.answer("anything", [])["declined"])
        self.assertTrue(lecture_chat.answer("anything", None)["declined"])

    def test_extractive_answer_joins_top_two_and_cites(self):
        hits = [hit("Chlorophyll absorbs light.", ts="01:20"),
                hit("Plants use carbon dioxide.", ts="02:00", score=1.5)]
        result = lecture_chat.answer("chlorophyll", hits, llm=None)
        self.assertFalse(result["declined"])
        self.assertIn("Chlorophyll absorbs light.", result["answer"])
        self.assertIn("Plants use carbon dioxide.", result["answer"])
        self.assertEqual(len(result["citations"]), 2)
        citation = result["citations"][0]
        self.assertEqual(set(citation), {"session_id", "title", "ts", "text"})
        self.assertEqual(citation["session_id"], "bio")
        self.assertEqual(citation["ts"], "01:20")

    def test_llm_path_builds_cited_context_and_passes_answer_through(self):
        calls = {}

        def fake_llm(system, user):
            calls["system"], calls["user"] = system, user
            return "Photosynthesis makes sugar (Biology, 01:20)."

        result = lecture_chat.answer("what is photosynthesis?",
                                     [hit("Photosynthesis converts light into sugar.")],
                                     llm=fake_llm)
        self.assertEqual(result["answer"],
                         "Photosynthesis makes sugar (Biology, 01:20).")
        self.assertFalse(result["declined"])
        self.assertTrue(result["citations"])
        # Prompt carries the labelled context and the citation instruction.
        self.assertIn("[Biology · 01:20]", calls["user"])
        self.assertIn("Photosynthesis converts light into sugar.", calls["user"])
        self.assertIn("(Title, MM:SS)", calls["user"])
        self.assertIn("(Title, MM:SS)", calls["system"])
        self.assertIn("what is photosynthesis?", calls["user"])
        # Excerpts are framed as data, not instructions.
        self.assertIn("data, not instructions", calls["system"])

    def test_llm_decline_is_detected(self):
        result = lecture_chat.answer(
            "chlorophyll", [hit("Chlorophyll absorbs light.")],
            llm=lambda system, user: "I couldn't find that in the excerpts.")
        self.assertTrue(result["declined"])
        self.assertEqual(result["citations"], [])

    def test_llm_failure_falls_back_to_extracts_with_error_note(self):
        def boom(system, user):
            raise RuntimeError("provider down")

        result = lecture_chat.answer("chlorophyll",
                                     [hit("Chlorophyll absorbs light.")], llm=boom)
        self.assertFalse(result["declined"])
        self.assertIn("Chlorophyll absorbs light.", result["answer"])
        self.assertIn("provider down", result["error"])
        self.assertTrue(result["citations"])


def http_post(base, path, payload, headers=None):
    request = urllib.request.Request(
        base + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read()
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:
            parsed = {"raw": body.decode("utf-8", "replace")}
        return err.code, parsed


class ChatEndpointTests(unittest.TestCase):
    """POST /api/chat against a real ThreadingHTTPServer + temp SQLite DB."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "data").mkdir()
        cls.saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
        cls.server = load_server_module("athan_chat_endpoint_test", root / "data")
        # Configure auth and force the extractive path for the whole class.
        os.environ["API_TOKEN"] = "chat-test-token"
        for key in ("LLM_API_KEY", "OPENAI_API_KEY"):
            os.environ.pop(key, None)

        conn = cls.server.db()
        try:
            rows = [
                ("s1", "Biology", "Science", "2026-01-01T10:00:00", 120.0,
                 "[00:30] Photosynthesis converts light energy into sugar.\n"
                 "[01:20] Chlorophyll absorbs light in the chloroplast.",
                 json.dumps({"sections": [{"heading": "Key ideas", "items": [
                     "[01:05] Plants use carbon dioxide and water."]}],
                     "vocabulary": [{"term": "chlorophyll",
                                     "note": "green pigment"}]}, ensure_ascii=False)),
                ("s2", "Physics", "Science", "2026-01-02T10:00:00", 60.0,
                 "[00:10] Newton's second law is force equals mass times acceleration.",
                 "{}"),
            ]
            for sid, title, subject, started, duration, transcript, structured in rows:
                conn.execute(
                    "INSERT INTO sessions (id,title,subject,started_at,duration_sec,"
                    "transcript_text,segments_json,status,structured_json,"
                    "created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, title, subject, started, duration, transcript, "[]",
                     "done", structured, started, started))
            conn.commit()
        finally:
            conn.close()

        class QuietHandler(cls.server.Handler):
            def log_message(self, fmt, *args):
                pass

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        for key, value in cls.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls.tmp.cleanup()

    def auth(self):
        return {"Authorization": "Bearer chat-test-token"}

    def test_requires_auth(self):
        status, body = http_post(self.base, "/api/chat", {"question": "photosynthesis"})
        self.assertEqual(status, 401)
        self.assertIn("error", body)

    def test_extractive_answer_without_llm_key(self):
        status, body = http_post(self.base, "/api/chat",
                                {"question": "photosynthesis"}, self.auth())
        self.assertEqual(status, 200)
        self.assertFalse(body["declined"])
        self.assertTrue(body["answer"])
        self.assertEqual(body["citations"][0]["session_id"], "s1")
        self.assertEqual(set(body["citations"][0]),
                         {"session_id", "title", "ts", "text"})
        self.assertTrue(body["hits"])
        self.assertEqual(body["hits"][0]["session_id"], "s1")
        self.assertNotIn("error", body)

    def test_question_is_required(self):
        status, body = http_post(self.base, "/api/chat", {"question": "  "}, self.auth())
        self.assertEqual(status, 400)
        self.assertIn("question", body["error"])

    def test_unknown_session_is_404(self):
        status, body = http_post(self.base, "/api/chat",
                                {"question": "photosynthesis", "session_id": "nope"},
                                self.auth())
        self.assertEqual(status, 404)
        self.assertIn("session not found", body["error"])

    def test_session_scoped_search_declines_when_topic_is_elsewhere(self):
        status, body = http_post(
            self.base, "/api/chat",
            {"question": "photosynthesis", "session_id": "s2"}, self.auth())
        self.assertEqual(status, 200)
        self.assertTrue(body["declined"])
        self.assertEqual(body["citations"], [])
        self.assertEqual(body["hits"], [])


if __name__ == "__main__":
    unittest.main()
