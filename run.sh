#!/bin/bash
# Starts the transcriber on http://localhost:8080 (creates the virtualenv on first run).
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -r backend/requirements.txt -q
fi
[ -f .env ] || cp .env.example .env
cd backend
# Single worker process on purpose: the job queue and semaphores live in this process.
# "python -m" keeps working if the project folder is moved or renamed.
exec ../.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8080}" --workers 1
