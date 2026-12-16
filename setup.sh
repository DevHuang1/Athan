#!/usr/bin/env bash
# One-time setup for a fresh machine (macOS, Apple Silicon).
# Creates .venv with a managed Python 3.12 (uv) and installs the ASR runtime.
# The model weights live in ./model — no download needed if you moved the folder.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it first:  brew install uv   (or https://docs.astral.sh/uv/getting-started/installation/)"
  exit 1
fi

# only-managed: avoids picking up broken system Pythons (e.g. Intel builds on arm64 Macs)
export UV_PYTHON_PREFERENCE=only-managed

if [ ! -d .venv ]; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt

if [ ! -d model/Raj-1.7B/mlx ]; then
  echo "WARNING: model/Raj-1.7B/mlx not found — copy the Raj-1.7B model folder into ./model/ first."
else
  echo "Model found: model/Raj-1.7B ($(du -sh model/Raj-1.7B | cut -f1))"
fi

echo
echo "Setup complete. Examples:"
echo "  .venv/bin/python -m app.main transcribe samples/promo-16k.wav"
echo "  .venv/bin/python -m app.main record --duration-sec 2700 --subject Physics --server-url https://YOUR-APP.up.railway.app"
echo "  .venv/bin/python app/live_test/server.py   # then open http://127.0.0.1:8765/"
