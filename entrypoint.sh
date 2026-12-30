#!/bin/bash
set -e

# Start uvicorn in background first — Render detects port immediately
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log &
UVICORN_PID=$!

sleep 2

# Build index at runtime if missing (pre-built chroma not in git, too large)
if [ ! -f data/chroma/chroma.sqlite3 ]; then
    echo "--- Building search index from source documents ---"
    python embeddings.py
    echo "--- Index built ---"
else
    echo "--- Index already exists, skipping build ---"
fi

wait $UVICORN_PID
