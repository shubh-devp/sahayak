#!/bin/bash
set -e

# Index is pre-built at Docker build time (multi-stage build).
# Just start uvicorn — Render detects port immediately.
exec uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log
