# Node base so the optional Notion MCP path can spawn
# `npx @notionhq/notion-mcp-server` (NOTION_VIA_MCP=1). The server itself is
# stdlib Python; if you never enable MCP mode this just costs a larger image.
FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*
# Postgres driver (only used when DATABASE_URL is set, e.g. on Railway).
RUN pip3 install --no-cache-dir --break-system-packages "psycopg[binary]"
WORKDIR /app
COPY server.py .
ENV PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    HOST=0.0.0.0
EXPOSE 8765
CMD ["python3", "server.py"]
