#!/bin/bash
set -e

# Start uvicorn — Render detects port immediately.
# Index is built in a background thread inside the same process (no extra model copy).
exec uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log
