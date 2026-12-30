#!/bin/bash
set -e

if [ ! -f data/chroma/chroma.sqlite3 ]; then
    echo "--- Building search index from source documents ---"
    python embeddings.py
    echo "--- Index built ---"
else
    echo "--- Index already exists, skipping build ---"
fi

exec uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log
