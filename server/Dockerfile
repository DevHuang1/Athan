# Build context is the repo ROOT (Railway: root directory "/", Dockerfile
# "server/Dockerfile"), so the web UI in app/live_test can be bundled too.
FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*
# Postgres driver (only used when DATABASE_URL is set, e.g. on Railway).
RUN pip3 install --no-cache-dir --break-system-packages "psycopg[binary]"
WORKDIR /app
COPY server/server.py .
COPY server/vad.py .
COPY server/lecture_chat.py .
COPY server/study.py .
COPY server/burmese_text.py .
COPY app/live_test/index.html /app/ui/index.html
COPY app/live_test/manifest.webmanifest app/live_test/sw.js app/live_test/icon.svg app/live_test/recorder-worklet.js /app/ui/
ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    UI_PATH=/app/ui/index.html
EXPOSE 8765
CMD ["python3", "server.py"]
