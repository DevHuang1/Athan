# Athan

*Athan (အသံ) — "voice."*

Capture a teacher's talk during a class period, transcribe it locally with the
**Raj-1.7B** Burmese speech-to-text model, send the transcript to a small
server on Railway, turn it into structured notes, save them to Notion, and
deliver the summary to the classroom Telegram group — automatically.

```
┌──────────────────────────────┐   transcript    ┌─────────────────────────────┐
│  Your Mac (Apple Silicon)    │ ──────────────▶ │  Railway server (server/)   │
│                              │   POST JSON     │                             │
│  app/main.py record          │                 │  stores session (SQLite)    │
│    mic → WAV chunks          │                 │  structures notes (LLM)     │
│    Raj MLX transcribe        │                 │  creates Notion page        │
│  app/live_test (browser app) │                 │  posts Telegram message     │
└──────────────────────────────┘                 └─────────────────────────────┘
        MLX runs only on Apple Silicon              stdlib-only Python service
```

> Why transcription stays on the Mac: Raj's MLX runtime needs Apple Silicon.
> Railway is Linux, so your Mac does capture + transcription during/after the
> period and sends only the **text** to Railway. Audio never leaves your machine.

## Folder layout

```
Athan/
├── model/Raj-1.7B/          # Raj weights (MLX + GGUF, ~4.4 GB) — Apache-2.0
├── app/
│   ├── main.py              # CLI: record / transcribe / upload
│   ├── capture.py           # microphone recording → chunked WAVs
│   ├── transcribe.py        # Raj MLX transcription
│   ├── client.py            # upload transcript to the server
│   └── live_test/           # browser live-test app (mic → transcript)
├── server/                  # Railway-ready server (Dockerfile included)
├── samples/promo-16k.wav    # short Burmese+English test clip
├── data/sessions/           # your recordings + transcripts (local only)
├── setup.sh                 # one-time environment setup
├── requirements.txt
└── THIRD_PARTY_NOTICES.md   # model/runtime licenses & attribution
```

## Moving this project

The whole folder is self-contained except the Python environment (which is
machine-specific). To move it anywhere (another folder or another Mac):

1. Copy the entire `Athan/` folder, including `model/` (~4.4 GB).
2. On the new machine run `./setup.sh` — it recreates `.venv`
   (Python 3.12 via `uv`; needs Apple Silicon + macOS, and `uv` installed:
   `brew install uv`).
3. Done — all paths inside the code are relative to the project folder.

## One-press UI (recommended)

```bash
./setup.sh        # one time
```

Then **double-click `Athan.command`** in Finder (it starts the local server and
opens `http://127.0.0.1:8765/` in your browser). In the page:

1. Fill **Class settings** once: Subject, Title, and (to use the full
   pipeline) your **Athan server URL** + **API token**. They are remembered
   in the browser on this Mac.
2. Press **Start** before class and **Stop** after.
3. Everything else is automatic: the Mac transcribes locally, then the
   finished transcript is uploaded to your server, which stores it, runs AI
   clean-up + structured notes, and posts to the classroom Telegram group.
   The page shows the final notes and delivery status.

Without a server URL the page still works fully offline: it shows AI notes
locally (using the LLM configured in `.env`) without uploading anything.
Keep the tab open for the period; the page holds a screen wake lock while
recording. `lsof -ti :8765 | xargs kill` stops the local server.

## Local usage (CLI)

```bash
cd Athan
./setup.sh        # one time

# 1) Quick test with the bundled sample clip
.venv/bin/python -m app.main transcribe samples/promo-16k.wav

# 2) Record a 45-minute period, transcribe, upload (Ctrl-C stops early;
#    whatever was recorded is still transcribed and uploaded)
.venv/bin/python -m app.main record \
  --duration-sec 2700 --subject "Physics" --title "Chapter 4: Waves" \
  --server-url https://YOUR-APP.up.railway.app

# Pick a different mic (e.g. iPhone Continuity mic appears in the list):
.venv/bin/python -m app.main record --list-devices

# Transcribe an existing recording later / re-upload after a network hiccup:
.venv/bin/python -m app.main transcribe data/sessions/2026-12-16_153000_physics
.venv/bin/python -m app.main upload data/sessions/2026-12-16_153000_physics \
  --server-url https://YOUR-APP.up.railway.app
```

### Long sessions (up to 1 hour)

```bash
caffeinate -is .venv/bin/python -m app.main record \
  --duration-sec 3600 --subject Physics --server-url https://YOUR-APP.up.railway.app
```

- `--duration-sec 3600` records a full hour (`0` = until Ctrl-C).
- `caffeinate -is` keeps the Mac awake for the hour (system and display sleep).
- Disk: ~115 MB of WAVs per hour (16 kHz mono). Transcription ~13–15 min for
  the hour (measured ~0.22× realtime), ~2.5 GB RAM.
- The server handles long transcripts: chunked cleanup + structuring with
  automatic retry/backoff on LLM rate limits (`LLM_MAX_RETRIES`). Cleanup is
  capped at `TRANSCRIPT_CLEANUP_MAX_CHARS` (default 150000) and gracefully
  skipped beyond it; structuring always processes the full transcript.
- Everything is stored per 30 s chunk, so an interrupted hour is never lost.

Notes:

- Grant microphone permission to your terminal app first
  (System Settings → Privacy & Security → Microphone).
- Recordings are saved as 30s WAV chunks, so an interrupted period never
  loses everything. Each session folder ends up with `audio/`,
  `transcript.txt`, `transcript.json`, and `session.json`.
- The bundled browser app (`app/live_test/`) is a quick way to sanity-check
  the mic/model before class:
  `.venv/bin/python app/live_test/server.py` → open http://127.0.0.1:8765/

## Railway server

`server/server.py` is a dependency-free Python service. Endpoints:

| Endpoint | Description |
|---|---|
| `GET /health` | liveness + config summary |
| `POST /api/sessions` | ingest a transcript (`{title, subject, started_at, transcript_text, segments}`), returns `202 {id}` and processes in the background |
| `GET /api/sessions` | list stored sessions |
| `GET /api/sessions/{id}` | full session incl. structured notes + delivery status |
| `POST /api/sessions/{id}/process` | re-run cleanup + structuring/delivery |

Processing pipeline per session: **transcript clean-up** (LLM fixes ASR
errors — misheard words, split Burmese syllables — while preserving
`[MM:SS]` timestamps; original is always kept, disable with
`TRANSCRIPT_CLEANUP=0`) → LLM structuring (long transcripts are chunked and
consolidated; extractive fallback if no LLM key) → Notion page →
Telegram message → optional agent webhook. Every external step is skipped
gracefully when its env vars are unset, and per-step status is recorded on
the session. Re-uploads of the same session are deduplicated (no duplicate
Notion pages or Telegram messages). All `/api/*` endpoints require the
`API_TOKEN` when one is set, including GETs.

### Deploy on Railway

1. Push this repo (or use Railway's deploy-from-folder) and create a service
   with **root directory `server/`** (it has a `Dockerfile`; Railway uses it
   automatically). Port comes from Railway's `PORT` env var.
2. Add a **Volume** mounted at `/data` and set `DATA_DIR=/data` — otherwise
   the SQLite database (`athan.db`) is on ephemeral disk and sessions vanish
   on redeploy. (For serious use, swap SQLite for Railway Postgres later.)
3. Set the variables below (see table). Generate a public domain for the service.
4. On your Mac, pass `--server-url https://<your-domain>` when recording
   (or export `ATHAN_SERVER_URL`).

### Environment variables (server)

| Variable | Required | Purpose |
|---|---|---|
| `API_TOKEN` | strongly recommended | shared secret; the client sends `Authorization: Bearer <token>` (set `ATHAN_API_TOKEN` locally or pass `--api-token`) |
| `DATA_DIR` | for persistence | where `athan.db` lives (use `/data` with a Volume) |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | optional | AI structuring of notes (any OpenAI-compatible API). This project's preset: OpenRouter free — `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=openrouter/free` (or pin e.g. `google/gemma-4-31b-it:free`). Long transcripts are chunked + consolidated. Without a key, a basic extractive fallback is used. Note free endpoints may log prompts |
| `TRANSCRIPT_CLEANUP=1` / `TRANSCRIPT_CLEANUP_MAX_CHARS` | optional, on by default with an LLM key | correct ASR errors with the LLM before structuring; original transcript preserved; long transcripts skip cleanup unless the cap is raised |
| `NOTION_TOKEN`, `NOTION_PARENT_PAGE_ID` | optional | create the structured notes page in Notion |
| `NOTION_VIA_MCP=1` | optional | create the Notion page through the official Notion MCP server (`@notionhq/notion-mcp-server` over stdio) instead of REST; falls back to REST on failure |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | optional | post the summary into the classroom group |
| `AGENT_WEBHOOK_URL` | optional | POST the processed session to your own AI agent |
| `AGENT_OWNS_DELIVERY=1` | optional | let that agent own Notion + Telegram (built-ins skipped, no duplicates) |

### Notion setup

1. Create an integration at notion.so/my-integrations → copy its secret (`NOTION_TOKEN`).
2. Share the parent page with that integration (page `…` → Connections → your integration).
3. `NOTION_PARENT_PAGE_ID` = the page ID from its URL.

### Telegram setup

1. Talk to **@BotFather** → `/newbot` → copy the token (`TELEGRAM_BOT_TOKEN`).
2. Add the bot to your classroom group. Get the group chat ID by messaging
   the group, then calling `https://api.telegram.org/bot<TOKEN>/getUpdates`
   and reading `message.chat.id` (groups look like `-100…`).
3. Set `TELEGRAM_CHAT_ID` to that ID.

### Notion via MCP

Two MCP options, both producing the same structured page:

1. **Built-in MCP mode (unattended):** set `NOTION_VIA_MCP=1`. The server
   spawns the official `@notionhq/notion-mcp-server` over stdio (Node is in
   the Docker image), calls its `API-post-page` tool with the same payload
   as the REST path, and falls back to REST if MCP fails. This uses the
   same `NOTION_TOKEN` integration secret.
2. **External agent with hosted Notion MCP:** set `AGENT_WEBHOOK_URL` to
   your agent (e.g. an Eve/agent service wired to the hosted Remote Notion
   MCP at `mcp.notion.com`, whose `notion-create-pages` tool takes Markdown
   content) and `AGENT_OWNS_DELIVERY=1` so the built-in steps are skipped.
   The server POSTs `{session_id, structured, transcript_text, …}`; your
   agent creates the page via MCP and/or posts to Telegram itself. The same
   payload is available anytime from `GET /api/sessions/{id}`.

> Note: the hosted Remote Notion MCP (`mcp.notion.com`) authenticates via
> OAuth (or a Business/Enterprise MCP token) — it does not accept plain
> integration tokens — which is why the unattended server path uses the
> stdio MCP server or REST with `NOTION_TOKEN`.

## Privacy & permission

You are recording a teacher and a classroom. Get permission from the
teacher/school first and follow your school's recording policy. Transcripts
are personal data: keep `API_TOKEN` set, keep the Railway volume private,
and don't commit `data/` or `.env` files (already in `.gitignore`).

## Troubleshooting

- `Bad CPU type in executable` for system Python → use `./setup.sh`; it uses
  uv-managed Python 3.12 and ignores broken Intel system builds.
- Upload fails (no network on campus Wi-Fi) → the transcript stays local;
  re-run the `upload` command above later.
- Wrong mic picked → `--list-devices`, then `--device <index-or-name>`.
- MP3/M4A files: the pipeline works with WAV internally; for manual files use
  WAV (no ffmpeg needed).

## License

Raj-1.7B weights are **Apache-2.0** (Raj adaptations © Aung Zay Thant 2026;
upstream Qwen3-ASR © Alibaba Cloud) — free for personal, educational, and
commercial use with attribution. See `THIRD_PARTY_NOTICES.md` and
`model/Raj-1.7B/LICENSE`. The capture/server code in this project is yours
to use and modify as you like.
