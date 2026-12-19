"""Tests for Notion delivery: the page is created with the first 100 blocks
and the remainder is appended in <=100-block batches over PATCH.

No network: http_json is mocked. The server module is imported by path with a
temporary DATA_DIR and no DATABASE_URL / .env.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_TMP = tempfile.TemporaryDirectory()


def _load_server():
    os.environ["DATA_DIR"] = _TMP.name
    os.environ.pop("DATABASE_URL", None)
    saved_no_dotenv = os.environ.get("ATHAN_NO_DOTENV")
    os.environ["ATHAN_NO_DOTENV"] = "1"
    old_cwd = os.getcwd()
    os.chdir(_TMP.name)
    try:
        spec = importlib.util.spec_from_file_location(
            "athan_notion_delivery_test", ROOT / "server" / "server.py")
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

NOTION_ENV = {"NOTION_TOKEN": "test-token", "NOTION_PARENT_PAGE_ID": "parent-page",
              "NOTION_API_BASE": "https://notion.test/v1", "NOTION_VIA_MCP": ""}


def session(text="[00:01] ဒီနေ့ သင်ခန်းစာ"):
    return {"id": "sess1234", "title": "Lesson", "subject": "Burmese",
            "transcript_text": text}


def structured_notes():
    """Enough sections to produce more than 100 Notion blocks (117)."""
    return {
        "title": "Lesson notes",
        "summary": "A summary.",
        "key_points": [f"key point {i}" for i in range(15)],
        "topics": [f"topic {i}" for i in range(15)],
        "homework": [f"homework {i}" for i in range(15)],
        "action_items": [f"action {i}" for i in range(15)],
        "questions": [f"question {i}" for i in range(15)],
        "vocabulary": [{"term": f"term {i}", "note": f"note {i}"} for i in range(15)],
    }


def block(i):
    return {"object": "block", "type": "paragraph",
            "paragraph": {"rich_text": [{"type": "text",
                                         "text": {"content": f"block {i}"}}]}}


class NotionPaginationTests(unittest.TestCase):
    def _run(self, http_json, blocks=None, env=None):
        notes, sess = structured_notes(), session()
        patches = [mock.patch.dict(os.environ, env or NOTION_ENV)]
        if blocks is not None:
            patches.append(mock.patch.object(srv, "_notion_blocks", return_value=blocks))
        patches.append(mock.patch.object(srv, "http_json", side_effect=http_json))
        for patch in reversed(patches):
            patch.start()
        try:
            return srv.create_notion_page(sess, notes)
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_create_sends_100_then_patches_the_rest(self):
        calls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120,
                           retries=0, method=None):
            calls.append({"url": url, "payload": payload, "method": method})
            if url.endswith("/pages"):
                return {"id": "page-1", "url": "https://notion.so/page-1"}
            return {}

        result = self._run(fake_http_json)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["id"], "page-1")
        self.assertEqual(result["url"], "https://notion.so/page-1")
        self.assertEqual(result["appended_blocks"], 1)  # 101 blocks total
        self.assertNotIn("append_error", result)

        create = calls[0]
        self.assertTrue(create["url"].endswith("/pages"))
        self.assertIsNone(create["method"])
        self.assertEqual(len(create["payload"]["children"]), 100)

        patches = calls[1:]
        self.assertEqual(len(patches), 1)
        self.assertTrue(patches[0]["url"].endswith("/blocks/page-1/children"))
        self.assertEqual(patches[0]["method"], "PATCH")
        self.assertEqual(len(patches[0]["payload"]["children"]), 1)
        self.assertEqual(patches[0]["payload"]["children"],
                         srv._notion_blocks(structured_notes(), session())[100:])

    def test_multiple_batches_are_capped_and_rate_limited(self):
        calls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120,
                           retries=0, method=None):
            calls.append({"url": url, "payload": payload, "method": method})
            if url.endswith("/pages"):
                return {"id": "page-2", "url": "https://notion.so/page-2"}
            return {}

        with mock.patch.object(srv.time, "sleep") as sleep:
            result = self._run(fake_http_json, blocks=[block(i) for i in range(250)])

        self.assertEqual(result["appended_blocks"], 150)  # 250 blocks total
        patch_calls = [c for c in calls if c["method"] == "PATCH"]
        self.assertEqual([len(c["payload"]["children"]) for c in patch_calls], [100, 50])
        self.assertTrue(all(len(c["payload"]["children"]) <= 100 for c in patch_calls))
        sleep.assert_called_once_with(srv._NOTION_APPEND_DELAY)

    def test_total_block_cap(self):
        calls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120,
                           retries=0, method=None):
            calls.append({"url": url, "payload": payload, "method": method})
            if url.endswith("/pages"):
                return {"id": "page-3", "url": "https://notion.so/page-3"}
            return {}

        with mock.patch.object(srv.time, "sleep"):
            result = self._run(fake_http_json, blocks=[block(i) for i in range(500)])

        self.assertEqual(result["appended_blocks"], srv._NOTION_MAX_BLOCKS - 100)
        patched = sum(len(c["payload"]["children"]) for c in calls
                      if c["method"] == "PATCH")
        self.assertEqual(100 + patched, srv._NOTION_MAX_BLOCKS)

    def test_append_failure_keeps_created_page(self):
        calls = []

        def fake_http_json(url, payload=None, headers=None, timeout=120,
                           retries=0, method=None):
            calls.append((url, method))
            if url.endswith("/pages"):
                return {"id": "page-4", "url": "https://notion.so/page-4"}
            raise RuntimeError("HTTP 502 from Notion")

        result = self._run(fake_http_json)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["id"], "page-4")
        self.assertEqual(result["appended_blocks"], 0)
        self.assertIn("HTTP 502", result["append_error"])
        self.assertEqual(len(calls), 2)  # create + one failed append


if __name__ == "__main__":
    unittest.main()
