#!/usr/bin/env python3
"""Athan server (Railway).

Receives a class transcript from the local capture app, stores it, then:
  1. structures it into notes (LLM API if configured, else extractive fallback)
  2. creates a structured Notion page (Notion REST API; swap point for Notion MCP)
  3. posts the summary to the classroom Telegram group
  4. optionally fires AGENT_WEBHOOK_URL so an external AI agent (e.g. one wired
     with the Notion MCP server) can take over steps 2-3 itself.

Storage: Postgres when DATABASE_URL is set (Railway injects it from its
Postgres service; needs psycopg), else SQLite under DATA_DIR for local dev.
No other pip dependencies.
"""
import argparse
import hashlib
import hmac
import html as html_mod
import io
import json
import os
import random
import re
import shlex
import wave
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _load_dotenv():
    """Fill missing env vars from a local .env file (dev convenience).

    Searches cwd, this file's directory, then the project root. Real
    environment variables (e.g. set by Railway) always take precedence;
    values are never printed. Production deployments don't need this.
    """
    here = Path(__file__).resolve().parent
    for cand in (Path.cwd() / ".env", here / ".env", here.parent / ".env"):
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
        return


_load_dotenv()

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent / "data"))
DB_PATH = DATA_DIR / "athan.db"
# Older Athan DBs used raj.db; adopt one if present (fresh Railway volumes
# start empty, so this only matters for local data).
if not DB_PATH.exists() and (DATA_DIR / "raj.db").exists():
    DB_PATH = DATA_DIR / "raj.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT, subject TEXT, class_group TEXT, started_at TEXT,
    duration_sec REAL, transcript_text TEXT, segments_json TEXT,
    status TEXT, structured_json TEXT, notion_page_id TEXT, notion_url TEXT,
    telegram_sent INTEGER DEFAULT 0, agent_webhook_sent INTEGER DEFAULT 0,
    error TEXT, created_at TEXT, updated_at TEXT,
    client_session_id TEXT, fingerprint TEXT,
    cleaned_text TEXT, clean_method TEXT,
    recorder TEXT, chat_id TEXT
)
"""
# Indexes are created in db() AFTER column migration, so pre-existing DBs
# (whose table lacks the new columns) don't fail on index creation.
INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_fingerprint
    ON sessions(fingerprint) WHERE fingerprint IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_client_id
    ON sessions(client_session_id) WHERE client_session_id IS NOT NULL;
"""


DATABASE_URL = os.environ.get("DATABASE_URL", "")
MIGRATION_COLUMNS = ("client_session_id", "fingerprint", "cleaned_text", "clean_method",
                     "recorder", "chat_id")
# The one-press web UI, served at "/" (also used by the local live-test server).
UI_PATH = Path(os.environ.get("UI_PATH")
               or Path(__file__).resolve().parent.parent / "app" / "live_test" / "index.html")


def using_postgres():
    return bool(DATABASE_URL)


def _pg_sql(sql):
    """Convert sqlite-style placeholders to psycopg ones."""
    return sql.replace("?", "%s")


class _PGCursor:
    def __init__(self, cur):
        self.cur = cur

    def fetchone(self):
        return self.cur.fetchone()

    def fetchall(self):
        return self.cur.fetchall()

    def __iter__(self):
        return iter(self.cur)


class PGConn:
    """Minimal sqlite3.Connection-compatible wrapper over psycopg.

    The rest of the server was written against sqlite3 (`?` placeholders,
    executescript), so this adapter keeps one code path for both backends.
    Rows are dicts (psycopg dict_row), which supports the same row["col"]
    and dict(row) access used for sqlite3.Row.
    """

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        return _PGCursor(self.conn.execute(_pg_sql(sql), params))

    def executescript(self, script):
        for stmt in (s.strip() for s in script.split(";")):
            if stmt:
                self.conn.execute(stmt)

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()


def _pg_db():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "DATABASE_URL is set but psycopg is not installed. "
            "Install it with:  .venv/bin/pip install 'psycopg[binary]'") from e
    conn = PGConn(psycopg.connect(DATABASE_URL, row_factory=dict_row))
    conn.execute(SCHEMA)
    conn.execute(SETTINGS_SCHEMA)
    cols = {r["column_name"] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name='sessions'").fetchall()}
    for col in MIGRATION_COLUMNS:
        if col not in cols:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} TEXT")
    conn.commit()
    conn.executescript(INDEXES)
    conn.commit()
    return conn


SETTINGS_SCHEMA = "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)"


def get_setting(key, default=None):
    """Runtime setting from the settings table (set from the UI), e.g. the
    Telegram chat id. Falls back to default (usually an env var)."""
    try:
        conn = db()
        try:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        finally:
            conn.close()
    except Exception:
        return default
    return (row["value"] if row and row["value"] else default)


def set_setting(key, value):
    conn = db()
    try:
        conn.execute("DELETE FROM settings WHERE key=?", (key,))
        if value:
            conn.execute("INSERT INTO settings (key, value) VALUES (?,?)", (key, value))
        conn.commit()
    finally:
        conn.close()


def db():
    if using_postgres():
        return _pg_db()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.execute(SETTINGS_SCHEMA)
    # Migrations for DBs created before client_session_id/fingerprint existed.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    for col in MIGRATION_COLUMNS:
        if col not in cols:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} TEXT")
    conn.commit()
    conn.executescript(INDEXES)
    conn.commit()
    return conn


def row_to_dict(row):
    if row is None:
        return None
    d = dict(row)
    for k in ("segments_json", "structured_json"):
        v = d.pop(k, None)
        try:
            d[k[:-5]] = json.loads(v) if v else ([] if k == "segments_json" else None)
        except Exception:
            d[k[:-5]] = v
    return d


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def http_json(url, payload=None, headers=None, timeout=120, retries=0):
    """JSON HTTP call. retries>0 retries on 429/5xx with backoff (for LLM
    rate limits on long sessions); other errors fail immediately."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
        req.add_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if attempt < retries and (e.code == 429 or 500 <= e.code < 600):
                delay = min(60.0, 2.0 ** attempt) + random.uniform(0, 1)
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after:
                    try:
                        delay = min(120.0, float(retry_after))
                    except ValueError:
                        pass
                print(f"HTTP {e.code} from {url}; retry {attempt + 1}/{retries} "
                      f"in {delay:.0f}s", flush=True)
                time.sleep(delay)
                attempt += 1
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {body[:500]}") from e


# ---------------------------------------------------------------- structuring
_NOTES_SCHEMA = (
    "Reply with ONLY a JSON object with keys: title (string), summary "
    "(2-4 sentences), key_points (array of strings), topics (array of "
    "strings), homework (array of strings), action_items (array of "
    "strings), vocabulary (array of {term, note}), questions (array of "
    "strings the teacher asked or left open), sections (array of "
    "{heading, items} where items is an array of strings).")
_NOTES_SYSTEM = (
    "You turn a class lecture transcript (mostly Burmese, some English) into "
    "clean student notes. Preserve Burmese wording for key terms. "
    "The transcript comes from speech recognition, so it contains mistakes: "
    "where a word is clearly misheard you may correct it (and you may fill in "
    "an obvious slipped word), but never invent content that was not said.\n"
    "ADAPT the notes to the subject. Choose `sections` headings that fit what "
    "was actually taught, e.g. for machine learning: 'Concepts', 'Formulas', "
    "'Code', 'Derivation', 'Examples', 'Common mistakes'; for a language "
    "class: 'Grammar patterns', 'Example sentences', 'Pronunciation'; for "
    "history: 'Timeline', 'People', 'Causes'. Skip empty sections; keep "
    "headings short. Each section item is one self-contained point, and may "
    "contain light markdown (bold terms, inline math like $L = -\\sum y \\log p$, "
    "`code`) since it is rendered as markdown. " + _NOTES_SCHEMA)
_CHUNK_SYSTEM = (
    "You extract study notes from one chunk of a class lecture transcript "
    "(mostly Burmese, some English). Preserve Burmese wording for key terms. "
    "Reply with ONLY a JSON object with keys: summary (1-2 sentences), "
    "key_points (array of strings), topics (array of strings), homework "
    "(array of strings), action_items (array of strings), vocabulary "
    "(array of {term, note}), questions (array of strings).")


def _llm_chat(system, user, api_key, base, model):
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    resp = http_json(f"{base}/chat/completions", payload,
                     {"Authorization": f"Bearer {api_key}"},
                     retries=int(os.environ.get("LLM_MAX_RETRIES") or 4))
    content = resp["choices"][0]["message"]["content"]
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < 0:
        raise RuntimeError("LLM did not return JSON")
    return json.loads(content[start:end + 1])


def _split_transcript(text, max_chars=12000):
    """Split on line boundaries so a 45-min transcript fits the LLM context."""
    chunks, cur = [], ""
    for line in (text or "").splitlines():
        if cur and len(cur) + len(line) + 1 > max_chars:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks or [text or ""]


def _norm_notes(data, session, method):
    sections = []
    for s in data.get("sections") or []:
        if not isinstance(s, dict):
            continue
        heading = str(s.get("heading") or "").strip()
        items = [str(x).strip() for x in (s.get("items") or []) if str(x).strip()]
        if heading and items:
            sections.append({"heading": heading[:120], "items": items[:20]})
    return {
        "title": data.get("title") or session.get("title") or "Class notes",
        "summary": data.get("summary") or "",
        "key_points": [str(x) for x in data.get("key_points") or []],
        "topics": [str(x) for x in data.get("topics") or []],
        "homework": [str(x) for x in data.get("homework") or []],
        "action_items": [str(x) for x in data.get("action_items") or []],
        "vocabulary": [v for v in (data.get("vocabulary") or []) if isinstance(v, dict)],
        "questions": [str(x) for x in data.get("questions") or []],
        "sections": sections[:12],
        "method": method,
    }


def notes_to_markdown(structured, session=None):
    """Render structured notes as a clean .md file."""
    s = structured or {}
    session = session or {}
    out = [f"# {s.get('title') or 'Class notes'}", ""]
    meta = " · ".join(str(x) for x in (session.get("subject"),
                                      session.get("started_at")) if x)
    if meta:
        out += [f"_{meta}_", ""]
    if s.get("summary"):
        out += ["## Summary", "", str(s["summary"]), ""]
    for key, label in (("key_points", "Key points"), ("topics", "Topics"),
                       ("homework", "Homework"), ("action_items", "Action items"),
                       ("questions", "Open questions")):
        items = s.get(key) or []
        if items:
            out += [f"## {label}", ""] + [f"- {x}" for x in items] + [""]
    for sec in s.get("sections") or []:
        out += [f"## {sec.get('heading')}", ""] + [f"- {x}" for x in sec.get("items") or []] + [""]
    vocab = s.get("vocabulary") or []
    if vocab:
        out += ["## Vocabulary", "", "| Term | Note |", "|---|---|"]
        out += [f"| {v.get('term','')} | {v.get('note','')} |" for v in vocab] + [""]
    out += ["---", f"_Generated by Athan · {s.get('method', '')}_", ""]
    return "\n".join(out)


def llm_structure(session):
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    base = (os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL") or "gpt-4o-mini"
    transcript = session.get("transcript_text") or ""
    chunks = _split_transcript(transcript)
    head = f"Subject: {session.get('subject','')}\nTitle: {session.get('title','')}\n\n"
    if len(chunks) == 1:
        data = _llm_chat(_NOTES_SYSTEM, f"{head}Transcript:\n{chunks[0]}",
                         api_key, base, model)
        return _norm_notes(data, session, f"llm:{model}")
    # Long period: extract per chunk, then consolidate the extracts.
    extracts = []
    for i, chunk in enumerate(chunks, 1):
        part = _llm_chat(_CHUNK_SYSTEM, f"{head}Chunk {i}/{len(chunks)}:\n{chunk}",
                         api_key, base, model)
        extracts.append(_norm_notes(part, session, "chunk"))
    joiner = "\n\n".join(
        f"--- Extract {i} ---\n{json.dumps(e, ensure_ascii=False)}"
        for i, e in enumerate(extracts, 1))
    data = _llm_chat(
        _NOTES_SYSTEM,
        f"{head}The lecture was split into {len(chunks)} chunks; here are "
        f"per-chunk extracts. Merge them into one coherent set of notes, "
        f"de-duplicating repeated points:\n{joiner[:30000]}",
        api_key, base, model)
    return _norm_notes(data, session, f"llm:{model} (chunked x{len(chunks)})")


def fallback_structure(session):
    text = session.get("transcript_text") or ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?။])\s+", text) if s.strip()]
    return {
        "title": session.get("title") or "Class notes",
        "summary": " ".join(sentences[:3]) or text[:600],
        "key_points": sentences[:5],
        "topics": [], "homework": [], "action_items": [],
        "vocabulary": [], "questions": [],
        "method": "extractive-fallback (set LLM_API_KEY for AI structuring)",
    }


# ------------------------------------------------------------------ ASR proxy
def _multipart_wav(wav_bytes, filename="audio.wav"):
    """Build an OpenAI-style multipart body for /v1/audio/transcriptions."""
    boundary = "----athan" + uuid.uuid4().hex
    head = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n").encode()
    model = (f"\r\n--{boundary}\r\n"
             'Content-Disposition: form-data; name="model"\r\n\r\n'
             "whisper-1").encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return b"".join([head, wav_bytes, model, tail]), \
        f"multipart/form-data; boundary={boundary}"


def _split_wav(wav_bytes, max_sec=30):
    """Split a PCM WAV into <= max_sec mono pieces.

    The llama.cpp ASR context is finite: long audio silently truncates. Any
    long upload (e.g. the UI's "only when I stop" mode) is split here so the
    whole transcript is covered.
    """
    with wave.open(io.BytesIO(wav_bytes)) as w:
        params = w.getparams()
        rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    frame_size = ch * sw
    step = rate * max_sec * frame_size
    if len(frames) <= step:
        return [wav_bytes]
    pieces = []
    for start in range(0, len(frames), step):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams(params)
            out.writeframes(frames[start:start + step])
        pieces.append(buf.getvalue())
    return pieces


def _asr_request(asr, wav_bytes):
    body, ctype = _multipart_wav(wav_bytes)
    req = urllib.request.Request(asr + "/v1/audio/transcriptions", data=body, method="POST")
    req.add_header("Content-Type", ctype)
    with urllib.request.urlopen(req, timeout=900) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    text = result.get("text") or ""
    language = result.get("language")
    # llama.cpp's ASR output looks like "language Burmese<asr_text>…".
    if "<asr_text>" in text:
        prefix, _, text = text.partition("<asr_text>")
        if language is None and prefix.lower().startswith("language "):
            language = prefix[len("language "):].strip()
    if language in ("None", "", None):
        language = None
    return text.strip(), language


def transcribe_via_asr(wav_bytes):
    """Send a WAV to the ASR service (llama.cpp server running the Raj GGUF).

    ASR_URL is the service base URL, e.g. http://athan-asr.railway.internal:8080
    on Railway's private network. Long audio is split into 30 s pieces first.
    Returns {text, language, seconds, chunks}.
    """
    asr = (os.environ.get("ASR_URL") or "").rstrip("/")
    if not asr:
        raise RuntimeError(
            "No ASR configured. Set ASR_URL to a llama.cpp server running Raj "
            "(or use the local server on this Mac, which runs Raj via MLX).")
    t0 = time.time()
    pieces = _split_wav(wav_bytes)
    texts, language = [], None
    for piece in pieces:
        text, lang = _asr_request(asr, piece)
        if text:
            texts.append(text)
        language = language or lang
    return {"text": " ".join(texts),
            "language": language,
            "seconds": round(time.time() - t0, 2),
            "chunks": len(pieces),
            "audio_bytes": len(wav_bytes)}


# -------------------------------------------------------- transcript cleanup
_CLEAN_SYSTEM = (
    "You correct errors in an automatic speech-to-text transcript of a class "
    "lecture (mostly Burmese, sometimes mixed with English). The ASR output "
    "may have misheard words, Burmese syllables split into unnatural pieces, "
    "missing punctuation, and wrong English terms.\n"
    "Rules:\n"
    "1. Keep the language as spoken — Burmese stays Burmese, English stays "
    "English. Do NOT translate or summarize.\n"
    "2. Fix obvious recognition errors and join incorrectly split Burmese "
    "syllables into natural words. Keep originally correct wording.\n"
    "3. Keep every [MM:SS] timestamp marker exactly as-is and keep one "
    "transcript line per input line.\n"
    "4. Do not invent, add, remove or re-order content. Same information only.\n"
    "5. Reply with ONLY the corrected transcript text — no explanation, no "
    "markdown, no JSON."
)


def _llm_text(system, user, api_key, base, model):
    """Plain-text variant of _llm_chat (for transcript correction)."""
    payload = {
        "model": model, "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    resp = http_json(f"{base}/chat/completions", payload,
                     {"Authorization": f"Bearer {api_key}"},
                     retries=int(os.environ.get("LLM_MAX_RETRIES") or 4))
    text = (resp["choices"][0]["message"]["content"] or "").strip()
    # Some models wrap plain output in a markdown code fence.
    lines = text.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def clean_transcript(session):
    """Fix ASR errors with the LLM before structuring.

    Returns (cleaned_text, meta). cleaned_text is None when skipped/failed;
    the original transcript is never modified or lost. Disable with
    TRANSCRIPT_CLEANUP=0. Max input length is capped to protect free-tier
    rate limits (TRANSCRIPT_CLEANUP_MAX_CHARS, default 150000 ≈ a 1-hour
    session). LLM calls retry on 429/5xx (LLM_MAX_RETRIES, default 4).
    """
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, {"status": "skipped", "detail": "no LLM key — original transcript used"}
    if os.environ.get("TRANSCRIPT_CLEANUP") in ("0", "false", "False"):
        return None, {"status": "disabled", "detail": "TRANSCRIPT_CLEANUP=0"}
    text = session.get("transcript_text") or ""
    if not text.strip():
        return None, {"status": "skipped", "detail": "empty transcript"}
    max_chars = int(os.environ.get("TRANSCRIPT_CLEANUP_MAX_CHARS") or 150000)
    base = (os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL") or "gpt-4o-mini"
    head = f"Subject: {session.get('subject','')}\nTitle: {session.get('title','')}\n\n"
    if len(text) > max_chars:
        return None, {"status": "skipped",
                      "detail": f"transcript longer than {max_chars} chars — raise TRANSCRIPT_CLEANUP_MAX_CHARS to clean it"}
    chunks = _split_transcript(text)
    cleaned = []
    for i, chunk in enumerate(chunks, 1):
        part = ""
        for _attempt in range(2):  # free models sometimes return nothing
            part = _llm_text(_CLEAN_SYSTEM,
                             f"{head}Correct this transcript chunk {i}/{len(chunks)}:\n{chunk}",
                             api_key, base, model)
            if part:
                break
        if not part:
            # Never keep a partial correction: a missing chunk would silently
            # drop part of the lecture from the notes. Use the original.
            return None, {"status": "error",
                          "detail": f"empty correction for chunk {i}/{len(chunks)}"}
        cleaned.append(part)
    result = "\n".join(cleaned).strip()
    if not result:
        return None, {"status": "error", "detail": "LLM returned empty correction"}
    # Sanity guard: a correction must keep the timestamp markers and a
    # plausible length. Otherwise keep the original (never store junk).
    ts_markers = len(re.findall(r"\[\d{1,2}:\d{2}\]", text))
    if ts_markers and not re.search(r"\[\d{1,2}:\d{2}\]", result):
        return None, {"status": "error", "detail": "correction dropped [MM:SS] timestamps"}
    if not 0.5 <= len(result) / max(len(text), 1) <= 1.5:
        return None, {"status": "error",
                      "detail": f"implausible length ({len(text)} -> {len(result)} chars)"}
    return result, {"status": "ok", "method": f"llm-clean:{model}",
                    "chunks": len(chunks), "chars_before": len(text),
                    "chars_after": len(result)}


def structure_with_cleanup(session):
    """Clean ASR errors, then structure into notes.

    Returns (structured, cleaned_text, clean_meta). Used by both the server
    pipeline and the browser live-test /structure endpoint so both get the
    same corrected transcript.
    """
    clean_text, clean_meta = clean_transcript(session)
    notes_input = dict(session)
    if clean_text:
        notes_input["transcript_text"] = clean_text
    structured = llm_structure(notes_input) or fallback_structure(notes_input)
    structured["transcript_cleanup"] = clean_meta
    structured["markdown"] = notes_to_markdown(structured, session)
    return structured, clean_text, clean_meta


# ------------------------------------------------------------------- delivery
def _notion_blocks(structured, session):
    def para(text):
        return {"object": "block", "type": "paragraph",
                "paragraph": {"rich_text": [{"type": "text", "text": {"content": str(text)[:2000]}}]}}

    def heading(text):
        return {"object": "block", "type": "heading_2",
                "heading_2": {"rich_text": [{"type": "text", "text": {"content": str(text)[:2000]}}]}}

    def bullets(items):
        return [{"object": "block", "type": "bulleted_list_item",
                 "bulleted_list_item": {"rich_text": [{"type": "text",
                    "text": {"content": str(x)[:2000]}}]}} for x in items[:15]]

    blocks = []
    if structured.get("summary"):
        blocks += [heading("Summary"), para(structured["summary"])]
    for key, label in (("key_points", "Key points"), ("topics", "Topics"),
                       ("homework", "Homework"), ("action_items", "Action items"),
                       ("questions", "Open questions")):
        items = structured.get(key) or []
        if items:
            blocks += [heading(label)] + bullets(items)
    vocab = structured.get("vocabulary") or []
    if vocab:
        blocks += [heading("Vocabulary")] + bullets(
            f"{v.get('term','')} — {v.get('note','')}" for v in vocab)
    blocks += [heading("Full transcript (excerpt)"),
               para((session.get("transcript_text") or "")[:1800]),
               para(f"Stored on the Athan server as session {session['id']}.")]
    return blocks


def _notion_page_payload(session, structured, parent):
    return {
        "parent": {"type": "page_id", "page_id": parent},
        "properties": {"title": [{"text": {"content": (structured.get("title") or session.get("title") or "Class notes")[:2000]}}]},
        # Notion rejects >100 children per create; cap defensively.
        "children": _notion_blocks(structured, session)[:100],
    }


def create_notion_page_via_mcp(session, structured, parent, token):
    """Create the page through the official Notion MCP server over stdio.

    Spawns NOTION_MCP_COMMAND (default: the npm package
    @notionhq/notion-mcp-server, which authenticates with NOTION_TOKEN),
    speaks MCP JSON-RPC (`initialize` -> `tools/call API-post-page`), and
    returns the same {status,id,url} shape as the REST path. Requires Node
    in the image (see Dockerfile). Any failure raises; the caller falls
    back to the REST API.
    """
    cmd = shlex.split(os.environ.get("NOTION_MCP_COMMAND")
                      or "npx -y @notionhq/notion-mcp-server")
    env = {**os.environ, "NOTION_TOKEN": token}
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    try:
        def send(obj):
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()

        def recv(want_id):
            deadline = time.time() + 180
            while time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except Exception:
                    continue  # tolerate stray log lines on stdout
                if msg.get("id") == want_id:
                    return msg
            raise RuntimeError("Notion MCP server timed out / exited")

        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "athan", "version": "1.0"}}})
        recv(1)
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "API-post-page",
            "arguments": _notion_page_payload(session, structured, parent)}})
        resp = recv(2)
        if "error" in resp:
            raise RuntimeError(f"Notion MCP error: {resp['error']}")
        text = ""
        result = resp.get("result") or {}
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                text += item.get("text") or ""
        page_id = page_url = None
        m = re.search(r'"id"\s*:\s*"([^"]+)"', text)
        if m:
            page_id = m.group(1)
        m = re.search(r'"url"\s*:\s*"([^"]+)"', text)
        if m:
            page_url = m.group(1)
        if not page_url and page_id:
            page_url = f"https://www.notion.so/{page_id.replace('-', '')}"
        return {"status": "ok", "via": "notion-mcp", "id": page_id, "url": page_url}
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def create_notion_page(session, structured):
    """Create the structured-notes page in Notion.

    Default: Notion REST API with NOTION_TOKEN (unattended-friendly).
    Set NOTION_VIA_MCP=1 to create the page through the official Notion
    MCP server (@notionhq/notion-mcp-server over stdio) instead, falling
    back to REST if MCP fails. An external agent can also take over via
    AGENT_WEBHOOK_URL (see process_session).
    """
    token = os.environ.get("NOTION_TOKEN")
    parent = os.environ.get("NOTION_PARENT_PAGE_ID")
    if not token or not parent:
        return {"status": "skipped", "detail": "NOTION_TOKEN / NOTION_PARENT_PAGE_ID not set"}
    if os.environ.get("NOTION_VIA_MCP") in ("1", "true", "True"):
        try:
            return create_notion_page_via_mcp(session, structured, parent, token)
        except Exception as e:
            print(f"Notion MCP failed ({e}); falling back to REST API", flush=True)
    payload = _notion_page_payload(session, structured, parent)
    base = (os.environ.get("NOTION_API_BASE") or "https://api.notion.com/v1").rstrip("/")
    resp = http_json(f"{base}/pages", payload, {
        "Authorization": f"Bearer {token}", "Notion-Version": "2022-06-28"})
    return {"status": "ok", "via": "rest", "id": resp.get("id"), "url": resp.get("url")}


def telegram_base():
    return (os.environ.get("TELEGRAM_API_BASE") or "https://api.telegram.org").rstrip("/")


def telegram_chat_id(session=None):
    """Per-session group (chosen in the UI) wins, then the UI-saved default,
    then the env var."""
    if session and session.get("chat_id"):
        return str(session["chat_id"])
    return get_setting("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID")


def telegram_groups():
    """Groups known to the UI: [{'id', 'title'}], with the current default."""
    try:
        groups = json.loads(get_setting("telegram_groups") or "[]")
    except Exception:
        groups = []
    default = telegram_chat_id()
    if default and not any(str(g.get("id")) == str(default) for g in groups):
        groups.insert(0, {"id": default, "title": "Default group"})
    return {"groups": groups, "default_chat_id": default}


def telegram_recorded_chats():
    """Chats seen in received updates (webhook or polling), newest first."""
    try:
        data = json.loads(get_setting("telegram_chats") or "[]")
    except Exception:
        return []
    return [c for c in data if isinstance(c, dict) and c.get("id") is not None]


def telegram_record_chat(chat):
    """Remember a chat from an update so the UI can list it later.

    Needed with a webhook active: Telegram refuses getUpdates then, so the
    chat-picker in the web UI reads these recorded chats instead.
    """
    if not isinstance(chat, dict) or chat.get("id") is None:
        return
    entry = {"id": chat["id"],
             "title": chat.get("title") or chat.get("username")
                      or chat.get("first_name") or str(chat["id"]),
             "type": chat.get("type")}
    chats = [c for c in telegram_recorded_chats() if c["id"] != entry["id"]]
    if not chats or chats[0] != entry:
        set_setting("telegram_chats", json.dumps([entry] + chats, ensure_ascii=False))


def telegram_discover_chats():
    """Chats the bot has seen in recent updates (groups show up as soon as
    the bot is added to them). Returns (chats, current_chat_id).

    With a webhook active (the Railway deployment) getUpdates is refused by
    Telegram, so this falls back to the chats recorded from webhook updates.
    """
    chats = {c["id"]: c for c in telegram_recorded_chats()}
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token and not chats:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set on the server")
    if token:
        try:
            resp = http_json(f"{telegram_base()}/bot{token}/getUpdates?timeout=0", retries=2)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("description") or "getUpdates failed")
            for update in resp.get("result") or []:
                for key in ("message", "edited_message", "channel_post", "my_chat_member", "chat_member"):
                    obj = update.get(key)
                    if isinstance(obj, dict) and obj.get("chat"):
                        c = obj["chat"]
                        chats[c["id"]] = {"id": c["id"],
                                          "title": c.get("title") or c.get("username") or str(c["id"]),
                                          "type": c.get("type")}
                        telegram_record_chat(c)
        except Exception:
            if not chats:
                raise
            # Webhook (or polling) is consuming updates: use recorded chats.
            print("Telegram getUpdates unavailable; using recorded chats", flush=True)
    return list(chats.values()), telegram_chat_id()


def telegram_save_chat(chat_id):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set on the server")
    info = http_json(f"{telegram_base()}/bot{token}/getChat?chat_id={chat_id}", retries=1)
    if not info.get("ok"):
        raise RuntimeError(info.get("description") or "getChat failed")
    chat = info.get("result") or {}
    saved_id = str(chat.get("id") or chat_id)
    saved_title = chat.get("title") or chat.get("username") or saved_id
    set_setting("telegram_chat_id", saved_id)
    # Keep a pickable list of groups for the per-recording dropdown.
    groups = telegram_groups()["groups"]
    groups = [g for g in groups if str(g.get("id")) != saved_id]
    groups.insert(0, {"id": saved_id, "title": saved_title})
    set_setting("telegram_groups", json.dumps(groups[:20], ensure_ascii=False))
    return {"id": saved_id, "title": saved_title}


def telegram_send_test():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = telegram_chat_id()
    if not token or not chat_id:
        raise RuntimeError("bot token or group chat id missing")
    resp = http_json(f"{telegram_base()}/bot{token}/sendMessage",
                     {"chat_id": chat_id,
                      "text": "✅ Athan test message — the bot can post here.",
                      "parse_mode": "HTML"})
    if not resp.get("ok"):
        raise RuntimeError(resp.get("description") or "sendMessage failed")
    return {"ok": True, "message_id": (resp.get("result") or {}).get("message_id")}


def send_telegram(session, structured, notion_url):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = telegram_chat_id(session)
    if not token or not chat_id:
        return {"status": "skipped", "detail": "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set"}
    esc = html_mod.escape
    lines = ["<b>📚 Class notes ready</b>",
             f"<b>{esc(structured.get('title') or session.get('title') or '')}</b>"]
    meta = " · ".join(x for x in [session.get("subject"), session.get("started_at")] if x)
    if meta:
        lines.append(esc(meta))
    if structured.get("summary"):
        lines += ["", esc(structured["summary"][:1200])]
    points = structured.get("key_points") or []
    if points:
        lines.append("")
        lines += [f"• {esc(p[:300])}" for p in points[:6]]
    homework = structured.get("homework") or structured.get("action_items") or []
    if homework:
        lines.append("")
        lines += [f"📝 {esc(p[:300])}" for p in homework[:5]]
    if notion_url:
        lines += ["", f'<a href="{esc(notion_url, quote=True)}">Open full notes in Notion</a>']
    lines.append(f"<i>Session {esc(session['id'][:8])}</i>")
    # Telegram limit is 4096 chars; drop trailing lines instead of cutting
    # mid-line/mid-tag (an unclosed <b>/<a> makes Telegram reject the message).
    text = ""
    for line in lines:
        candidate = f"{text}\n{line}" if text else line
        if len(candidate) > 3900:
            break
        text = candidate
    if not text:
        text = lines[0]
    resp = http_json(f"{telegram_base()}/bot{token}/sendMessage",
                     {"chat_id": chat_id, "text": text, "parse_mode": "HTML"})
    return {"status": "ok", "message_id": (resp.get("result") or {}).get("message_id")}


def _multipart(parts):
    """parts: list of (name, value, filename, content_type)."""
    boundary = "----athan" + uuid.uuid4().hex
    body = []
    for name, value, filename, ctype in parts:
        disp = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
        body.append(f"--{boundary}\r\nContent-Disposition: {disp}\r\n".encode())
        if ctype:
            body.append(f"Content-Type: {ctype}\r\n".encode())
        body.append(b"\r\n")
        body.append(value.encode("utf-8") if isinstance(value, str) else value)
        body.append(b"\r\n")
    body.append(f"--{boundary}--\r\n".encode())
    return b"".join(body), f"multipart/form-data; boundary={boundary}"


def telegram_api(method, payload=None, timeout=60):
    """Call one Telegram Bot API method; raises with Telegram's description."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set on the server")
    resp = http_json(f"{telegram_base()}/bot{token}/{method}", payload, timeout=timeout)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("description") or f"Telegram {method} failed")
    return resp


def telegram_send_message(chat_id, text):
    return telegram_api("sendMessage", {
        "chat_id": chat_id, "text": text, "parse_mode": "HTML",
        "disable_web_page_preview": True})


def telegram_send_document_file(chat_id, filename, content, mime="text/markdown"):
    """Upload a document (the .md notes) to a chat via sendDocument."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set on the server")
    body, ctype = _multipart([
        ("chat_id", str(chat_id), None, None),
        ("document", content, filename, mime),
    ])
    req = urllib.request.Request(f"{telegram_base()}/bot{token}/sendDocument",
                                 data=body, method="POST")
    req.add_header("Content-Type", ctype)
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    if not result.get("ok"):
        raise RuntimeError(result.get("description") or "sendDocument failed")
    return {"status": "ok", "message_id": (result.get("result") or {}).get("message_id")}


def send_telegram_document(structured, session=None):
    """Send the notes as a .md file after the summary message."""
    chat_id = telegram_chat_id(session)
    md = structured.get("markdown")
    if not chat_id or not md:
        return {"status": "skipped"}
    name = re.sub(r"[^\w\-.]+", "-", structured.get("title") or "notes").strip("-")[:60] or "notes"
    return telegram_send_document_file(chat_id, f"{name}.md", md.encode("utf-8"), "text/markdown")


def fire_agent_webhook(session, structured, notion):
    url = os.environ.get("AGENT_WEBHOOK_URL")
    if not url:
        return {"status": "skipped"}
    payload = {"event": "session.processed", "session_id": session["id"],
               "title": session.get("title"), "subject": session.get("subject"),
               "structured": structured, "notion": notion,
               "transcript_text": session.get("transcript_text"),
               "cleaned_text": session.get("cleaned_text"),
               "clean_method": session.get("clean_method")}
    headers = {}
    if os.environ.get("API_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['API_TOKEN']}"
    http_json(url, payload, headers, timeout=60)
    return {"status": "ok"}


def process_session(session_id):
    conn = db()
    try:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            return
        session = row_to_dict(row)
        conn.execute("UPDATE sessions SET status='processing', updated_at=? WHERE id=?",
                     (now_iso(), session_id))
        conn.commit()
    finally:
        conn.close()

    errors = []
    delivery = {}
    clean_text, clean_method = None, None
    try:
        try:
            structured, clean_text, clean_meta = structure_with_cleanup(session)
            clean_method = clean_meta.get("method")
            if clean_meta.get("status") == "error":
                errors.append(f"Transcript cleanup failed ({clean_meta.get('detail')}); used original transcript")
        except Exception as e:
            structured = fallback_structure(session)
            structured["transcript_cleanup"] = {"status": "error", "detail": str(e)}
            errors.append(f"LLM structuring failed ({e}); used fallback")
    except Exception as e:  # pragma: no cover
        structured = fallback_structure(session)
        structured["transcript_cleanup"] = {"status": "error", "detail": str(e)}
        errors.append(str(e))

    if clean_text:
        conn = db()
        try:
            conn.execute(
                "UPDATE sessions SET cleaned_text=?, clean_method=?, updated_at=? WHERE id=?",
                (clean_text, clean_method, now_iso(), session_id))
            conn.commit()
        finally:
            conn.close()
        # Make the corrected text available to downstream delivery steps.
        session["cleaned_text"] = clean_text
        session["clean_method"] = clean_method

    # If an external agent (e.g. one wired to the hosted Notion MCP +
    # Telegram) owns delivery, skip the built-ins to avoid duplicates.
    agent_owns = bool(os.environ.get("AGENT_WEBHOOK_URL")) and \
        os.environ.get("AGENT_OWNS_DELIVERY") in ("1", "true", "True")
    if agent_owns:
        notion = {"status": "skipped", "detail": "AGENT_OWNS_DELIVERY=1 (agent creates the Notion page, e.g. via Notion MCP)"}
        delivery["notion"] = notion
        delivery["telegram"] = {"status": "skipped", "detail": "AGENT_OWNS_DELIVERY=1 (agent posts to Telegram)"}
        try:
            delivery["agent_webhook"] = fire_agent_webhook(session, structured, notion)
        except Exception as e:
            delivery["agent_webhook"] = {"status": "error", "detail": str(e)}
            errors.append(f"Agent webhook: {e}")
        return _finish_session(session_id, structured, notion, delivery, errors)

    try:
        notion = create_notion_page(session, structured)
    except Exception as e:
        notion = {"status": "error", "detail": str(e)}
        errors.append(f"Notion: {e}")
    delivery["notion"] = notion

    try:
        delivery["telegram"] = send_telegram(session, structured, notion.get("url"))
        if delivery["telegram"].get("status") == "error":
            errors.append("Telegram failed")
    except Exception as e:
        delivery["telegram"] = {"status": "error", "detail": str(e)}
        errors.append(f"Telegram: {e}")

    try:
        delivery["telegram_document"] = send_telegram_document(structured, session)
    except Exception as e:
        delivery["telegram_document"] = {"status": "error", "detail": str(e)}
        errors.append(f"Telegram document: {e}")

    try:
        delivery["agent_webhook"] = fire_agent_webhook(session, structured, notion)
    except Exception as e:
        delivery["agent_webhook"] = {"status": "error", "detail": str(e)}
        errors.append(f"Agent webhook: {e}")

    return _finish_session(session_id, structured, notion, delivery, errors)


def _finish_session(session_id, structured, notion, delivery, errors):
    structured["delivery"] = delivery
    conn = db()
    try:
        conn.execute(
            "UPDATE sessions SET status='done', structured_json=?, notion_page_id=?, "
            "notion_url=?, telegram_sent=?, agent_webhook_sent=?, error=?, updated_at=? WHERE id=?",
            (json.dumps(structured, ensure_ascii=False), notion.get("id"), notion.get("url"),
             1 if delivery["telegram"].get("status") == "ok" else 0,
             1 if delivery["agent_webhook"].get("status") == "ok" else 0,
             "; ".join(errors) or None, now_iso(), session_id))
        conn.commit()
    finally:
        conn.close()
    print(f"[{session_id[:8]}] processed: {structured.get('method')} | "
          f"notion={notion.get('status')} telegram={delivery['telegram'].get('status')}", flush=True)


# --------------------------------------------------------------------- routes
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path} - {fmt % args}", flush=True)

    def _cors(self):
        # Lets the Athan browser UI (a local web page) call this API directly.
        # Safe with the wildcard because auth uses the Authorization header,
        # not cookies. Restrict with CORS_ALLOW_ORIGIN if preferred.
        self.send_header("Access-Control-Allow-Origin",
                         os.environ.get("CORS_ALLOW_ORIGIN") or "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _authorized(self):
        token = os.environ.get("API_TOKEN")
        if not token:
            return True
        given = self.headers.get("X-API-Key") or ""
        auth = self.headers.get("Authorization") or ""
        return hmac.compare_digest(given, token) or \
            hmac.compare_digest(auth, f"Bearer {token}")

    def do_GET(self):
        parts = [p for p in self.path.split("/") if p]
        if self.path == "/health":
            self._json({"ok": True, "service": "Athan server",
                        "storage": "postgres" if using_postgres() else "sqlite",
                        "llm": bool(os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")),
                        "notion": bool(os.environ.get("NOTION_TOKEN")),
                        "telegram": bool(os.environ.get("TELEGRAM_BOT_TOKEN")),
                        "asr": bool(os.environ.get("ASR_URL"))})
        elif self.path in ("/", "/index.html"):
            page = UI_PATH
            if not page.is_file():
                self._json({"error": "UI not found", "expected": str(page)}, 404)
                return
            data = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif parts and parts[0] == "api" and not self._authorized():
            # Transcripts are personal data: /api/* GETs need the token too.
            self._json({"error": "unauthorized"}, 401)
        elif parts == ["api", "telegram", "chats"]:
            try:
                chats, current = telegram_discover_chats()
                self._json({"chats": chats, "current_chat_id": current})
            except Exception as e:
                self._json({"error": str(e)}, 502)
        elif parts == ["api", "telegram", "groups"]:
            self._json(telegram_groups())
        elif parts == ["api", "sessions"]:
            conn = db()
            try:
                rows = conn.execute(
                    "SELECT id,title,subject,class_group,started_at,duration_sec,status,"
                    "notion_url,telegram_sent,created_at FROM sessions ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
                self._json({"sessions": [dict(r) for r in rows]})
            finally:
                conn.close()
        elif len(parts) == 3 and parts[:2] == ["api", "sessions"]:
            conn = db()
            try:
                row = conn.execute("SELECT * FROM sessions WHERE id=?", (parts[2],)).fetchone()
                if row is None:
                    self._json({"error": "session not found"}, 404)
                else:
                    self._json(row_to_dict(row))
            finally:
                conn.close()
        else:
            self._json({"error": "not found"}, 404)

    def _handle_transcribe(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 50 * 1024 * 1024:
            self._json({"error": f"bad upload size: {length}"}, 400)
            return
        data = self.rfile.read(length)
        if data[:4] != b"RIFF":
            self._json({"error": "expected a WAV file (RIFF header missing)"}, 400)
            return
        try:
            self._json(transcribe_via_asr(data))
        except Exception as e:
            self._json({"error": str(e)}, 502)

    def _handle_structure(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 5 * 1024 * 1024:
            self._json({"error": f"bad payload size: {length}"}, 400)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._json({"error": "invalid JSON"}, 400)
            return
        text = (payload.get("text") or "").strip()
        if not text:
            self._json({"error": "empty transcript text"}, 400)
            return
        sess = {"title": str(payload.get("title") or "Live test session"),
                "subject": str(payload.get("subject") or ""),
                "transcript_text": text}
        try:
            structured, clean_text, _ = structure_with_cleanup(sess)
            structured["cleaned_text"] = clean_text or ""
        except Exception as e:
            structured = fallback_structure(sess)
            structured["error"] = f"AI structuring failed ({e}); used fallback"
            structured["cleaned_text"] = ""
        self._json(structured)

    def do_POST(self):
        # UI endpoints (no stored data involved): raw WAV in, notes out.
        if self.path == "/transcribe":
            self._handle_transcribe()
            return
        if self.path == "/structure":
            self._handle_structure()
            return
        if not self._authorized():
            self._json({"error": "unauthorized"}, 401)
            return
        parts = [p for p in self.path.split("/") if p]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            self._json({"error": "invalid JSON"}, 400)
            return

        if self.path == "/api/telegram/chat":
            chat_id = str(payload.get("chat_id") or "").strip()
            if not chat_id:
                self._json({"error": "chat_id is required"}, 400)
                return
            try:
                self._json(telegram_save_chat(chat_id))
            except Exception as e:
                self._json({"error": str(e)}, 502)
        elif self.path == "/api/telegram/test":
            try:
                self._json(telegram_send_test())
            except Exception as e:
                self._json({"error": str(e)}, 502)
        elif self.path == "/api/sessions":
            sid = uuid.uuid4().hex
            t = now_iso()
            client_sid = (payload.get("client_session_id") or "").strip() or None
            fingerprint = hashlib.sha256(
                ((payload.get("started_at") or "") + "\n" +
                 (payload.get("transcript_text") or "")).encode("utf-8")
            ).hexdigest() if (payload.get("transcript_text") or "").strip() else None
            conn = db()
            try:
                existing = None
                if fingerprint:
                    existing = conn.execute(
                        "SELECT id,status FROM sessions WHERE fingerprint=?",
                        (fingerprint,)).fetchone()
                if existing is None and client_sid:
                    existing = conn.execute(
                        "SELECT id,status FROM sessions WHERE client_session_id=?",
                        (client_sid,)).fetchone()
                if existing is not None:
                    self._json({"id": existing["id"], "status": existing["status"],
                                "deduped": True}, 200)
                    return
                conn.execute(
                    "INSERT INTO sessions (id,title,subject,class_group,started_at,"
                    "duration_sec,transcript_text,segments_json,status,created_at,updated_at,"
                    "client_session_id,fingerprint,recorder,chat_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, payload.get("title", ""), payload.get("subject", ""),
                     payload.get("class_group", ""), payload.get("started_at", ""),
                     payload.get("duration_sec", 0), payload.get("transcript_text", ""),
                     json.dumps(payload.get("segments") or [], ensure_ascii=False),
                     "received", t, t, client_sid, fingerprint,
                     (payload.get("recorder") or "").strip()[:200],
                     (str(payload.get("chat_id")) if payload.get("chat_id") else None)))
                conn.commit()
            finally:
                conn.close()
            threading.Thread(target=process_session, args=(sid,), daemon=True).start()
            self._json({"id": sid, "status": "processing"}, 202)
        elif len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "process":
            conn = db()
            try:
                row = conn.execute("SELECT id FROM sessions WHERE id=?", (parts[2],)).fetchone()
            finally:
                conn.close()
            if row is None:
                self._json({"error": "session not found"}, 404)
                return
            threading.Thread(target=process_session, args=(parts[2],), daemon=True).start()
            self._json({"id": parts[2], "status": "processing"}, 202)
        else:
            self._json({"error": "not found"}, 404)


def main():
    parser = argparse.ArgumentParser(description="Athan server")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = parser.parse_args()
    db().close()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Athan server on http://{args.host}:{args.port}/ "
          f"(storage: {'postgres' if using_postgres() else DATA_DIR})", flush=True)
    print(f"  LLM: {'configured' if (os.environ.get('LLM_API_KEY') or os.environ.get('OPENAI_API_KEY')) else 'fallback (set LLM_API_KEY)'} | "
          f"Notion: {'configured' if os.environ.get('NOTION_TOKEN') else 'off'} | "
          f"Telegram: {'configured' if os.environ.get('TELEGRAM_BOT_TOKEN') else 'off'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
