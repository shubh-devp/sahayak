#!/bin/bash
set -e

# Start uvicorn in background so Render detects the port immediately
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log &
UVICORN_PID=$!

# Give uvicorn a moment to bind the port
sleep 2

# Build index if needed (runs while uvicorn is already serving traffic)
if [ ! -f data/chroma/chroma.sqlite3 ]; then
    echo "--- Building search index from source documents ---"
    python embeddings.py
    echo "--- Index built ---"
else
    echo "--- Index already exists, skipping build ---"
fi

# Wait for uvicorn to keep container alive
wait $UVICORN_PID
