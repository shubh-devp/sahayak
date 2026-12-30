#!/bin/bash
set -e

echo "--- Starting uvicorn ---"
exec uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log
