#!/usr/bin/env python3
"""Raj Live Test — tiny local server.

Serves index.html and exposes POST /transcribe (raw WAV body -> JSON).
Model is loaded once with mlx-qwen3-asr's Session API.
Run with the raj-venv interpreter:
    raj-venv/bin/python raj-live/server.py [--port 8765]
"""
import argparse
import json
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1] / "model" / "Raj-1.7B" / "mlx"
MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB

session = None
load_seconds = None


def load_model():
    global session, load_seconds
    from mlx_qwen3_asr import Session

    t0 = time.time()
    session = Session(model=str(MODEL_DIR))
    load_seconds = round(time.time() - t0, 2)
    print(f"Model loaded from {MODEL_DIR} in {load_seconds}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep console tidy
        print(f"{self.command} {self.path} - {fmt % args}", flush=True)

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/health":
            self._json({
                "ok": session is not None,
                "model": str(MODEL_DIR),
                "load_seconds": load_seconds,
            })
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/transcribe":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            self._json({"error": f"bad upload size: {length}"}, 400)
            return
        data = self.rfile.read(length)
        if not data[:4] == b"RIFF":
            self._json({"error": "expected a WAV file (RIFF header missing)"}, 400)
            return
        t0 = time.time()
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                f.write(data)
                f.flush()
                result = session.transcribe(f.name)
        except Exception as e:  # surface model errors to the page
            self._json({"error": f"transcription failed: {e}"}, 500)
            return
        self._json({
            "text": result.text or "",
            "language": result.language,
            "seconds": round(time.time() - t0, 2),
            "audio_bytes": length,
        })


def main():
    parser = argparse.ArgumentParser(description="Raj Live Test server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    load_model()
    server = HTTPServer((args.host, args.port), Handler)
    print(f"Raj Live Test ready at http://{args.host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
