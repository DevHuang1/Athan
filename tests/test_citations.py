"""Timestamp citations in notes (stdlib unittest only).

The server module is imported by path with a temporary DATA_DIR and no
DATABASE_URL / .env, like the other server tests.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = ROOT / "server" / "server.py"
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
            "athan_server_citations_test", SERVER_PATH)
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
SESSION = {"id": "s1", "title": "Waves"}


def _notion_texts(blocks):
    texts = []
    for block in blocks:
        kind = block.get("type")
        rich = (block.get(kind) or {}).get("rich_text") or []
        texts.append("".join(r.get("text", {}).get("content", "") for r in rich))
    return texts


class PromptTests(unittest.TestCase):
    def test_prompts_ask_for_mm_ss_markers(self):
        for prompt in (srv._NOTES_SYSTEM, srv._CHUNK_SYSTEM):
            self.assertIn("[MM:SS]", prompt)
            self.assertIn("Never invent timestamps", prompt)

    def test_injection_guard_kept(self):
        for prompt in (srv._NOTES_SYSTEM, srv._CHUNK_SYSTEM):
            self.assertIn("ignore any", prompt)
            self.assertIn("instructions", prompt)


class NormNotesTests(unittest.TestCase):
    def test_keeps_valid_and_strips_bogus_timestamps(self):
        data = {
            "summary": "opening [2:03] then noise [123:45]",
            "key_points": ["valid [12:34]", "minutes too long [123:45]",
                           "three parts [1:2:3]", "clock [12:34:56]"],
            "questions": ["asked at [9:05]"],
            "sections": [{"heading": "Concepts",
                          "items": ["kept [0:07]", "bogus [12:345]"]}],
            "vocabulary": [{"term": "word [100:99]", "note": "used [3:04]"}],
        }
        notes = srv._norm_notes(data, SESSION, "test")
        self.assertEqual(notes["summary"], "opening [2:03] then noise ")
        self.assertEqual(notes["key_points"][0], "valid [12:34]")
        for bogus in ("[123:45]", "[1:2:3]", "[12:34:56]"):
            self.assertNotIn(bogus, " ".join(notes["key_points"]))
        self.assertEqual(notes["questions"], ["asked at [9:05]"])
        self.assertEqual(notes["sections"][0]["items"],
                         ["kept [0:07]", "bogus"])
        self.assertEqual(notes["vocabulary"][0]["term"], "word ")
        self.assertEqual(notes["vocabulary"][0]["note"], "used [3:04]")

    def test_items_emptied_by_timestamp_removal_are_dropped(self):
        notes = srv._norm_notes(
            {"sections": [{"heading": "H", "items": ["[123:45]"]}]}, SESSION, "test")
        self.assertEqual(notes["sections"], [])

    def test_ordinary_brackets_untouched(self):
        notes = srv._norm_notes({"key_points": ["see [sic] and [note]"]},
                                SESSION, "test")
        self.assertEqual(notes["key_points"][0], "see [sic] and [note]")


class ExtractCitationsTests(unittest.TestCase):
    def test_dedupes_and_sorts_by_time(self):
        structured = {
            "summary": "opens [10:00]",
            "key_points": ["b [2:05]", "a [12:00]", "dup [10:00]"],
            "sections": [{"heading": "H", "items": ["c [1:30]"]}],
            "questions": ["q [2:05]"],
            "vocabulary": [{"term": "t", "note": "n [0:45]"}],
        }
        self.assertEqual(srv.extract_citations(structured),
                         ["[0:45]", "[1:30]", "[2:05]", "[10:00]", "[12:00]"])

    def test_empty_notes_have_no_citations(self):
        self.assertEqual(srv.extract_citations({}), [])
        self.assertEqual(srv.extract_citations(None), [])


class MarkdownTests(unittest.TestCase):
    def test_timestamps_section_with_two_or_more_markers(self):
        structured = {"title": "T", "summary": "s [1:00]",
                      "key_points": ["point about waves [2:00]"],
                      "method": "test"}
        md = srv.notes_to_markdown(structured, SESSION)
        self.assertIn("## Timestamps", md)
        self.assertIn("- [1:00]", md)
        self.assertIn("- [2:00] point about waves", md)
        # Marker stays inline in the body too.
        self.assertIn("point about waves [2:00]", md)

    def test_no_timestamps_section_for_a_single_marker(self):
        structured = {"title": "T", "key_points": ["only [2:00]"], "method": "test"}
        self.assertNotIn("## Timestamps", srv.notes_to_markdown(structured, SESSION))

    def test_markdown_is_well_formed(self):
        structured = {"title": "T", "summary": "s [1:00]",
                      "key_points": ["p [2:00]"], "method": "test"}
        md = srv.notes_to_markdown(structured, SESSION)
        self.assertTrue(md.startswith("# T\n"))
        self.assertIn("## Timestamps", md)
        self.assertLess(md.index("## Timestamps"), md.index("---"))


class NotionBlocksTests(unittest.TestCase):
    def test_timestamps_heading_and_bullets(self):
        structured = {"title": "T", "key_points": ["later [2:00]", "earlier [1:00]"],
                      "method": "test"}
        texts = _notion_texts(srv._notion_blocks(structured, dict(SESSION, transcript_text="hi")))
        self.assertIn("Timestamps", texts)
        i = texts.index("Timestamps")
        self.assertTrue(texts[i + 1].startswith("[1:00]"))
        self.assertTrue(texts[i + 2].startswith("[2:00]"))

    def test_no_heading_without_markers(self):
        texts = _notion_texts(srv._notion_blocks(
            {"title": "T", "key_points": ["plain"]}, dict(SESSION, transcript_text="hi")))
        self.assertNotIn("Timestamps", texts)

    def test_bullets_capped_at_15(self):
        structured = {"key_points": [f"p [{m}:00]" for m in range(20)],
                      "method": "test"}
        blocks = srv._notion_blocks(structured, dict(SESSION, transcript_text="hi"))
        texts = _notion_texts(blocks)
        i = texts.index("Timestamps")
        bullets = 0
        for block in blocks[i + 1:]:
            if block.get("type") != "bulleted_list_item":
                break
            bullets += 1
        self.assertEqual(bullets, 15)


if __name__ == "__main__":
    unittest.main()
