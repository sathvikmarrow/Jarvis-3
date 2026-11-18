#!/bin/bash
# Builds "Notes Transcriber.app" for macOS with Nuitka (Python compiled to machine code, no .py source inside).
# No API key or .env goes into the app: users enter their own key on first launch.
# Output: build/out/Notes Transcriber.app   (runs on Macs with the same chip type as the build machine)
set -e
cd "$(dirname "$0")"
# Nuitka cannot bundle Apple's own Python, so a standard CPython 3.12 is fetched with uv into build/ only.
export UV_PYTHON_INSTALL_DIR="$PWD/build/pythons" UV_CACHE_DIR="$PWD/build/uv-cache" UV_PYTHON_INSTALL_BIN=0
if [ ! -x build/bootstrap/bin/uv ]; then
  python3 -m venv build/bootstrap
  build/bootstrap/bin/pip install -q uv
fi
build/bootstrap/bin/uv python install 3.12
if [ ! -x build/venv/bin/python3.12 ]; then
  rm -rf build/venv
  "$(build/bootstrap/bin/uv python find 3.12)" -m venv build/venv
  build/venv/bin/pip install -q --upgrade pip
  build/venv/bin/pip install -q nuitka ordered-set zstandard -r backend/requirements-mac-app.txt
fi
rm -rf build/out
cd backend
../build/venv/bin/python -m nuitka \
  --mode=app \
  --macos-app-name="Notes Transcriber" \
  --macos-app-mode=ui-element \
  --macos-app-version=1.0 \
  --output-dir=../build/out \
  --output-filename="Notes Transcriber" \
  --include-package=app \
  --include-package=uvicorn \
  --include-module=anyio._backends._asyncio \
  --include-data-dir=../frontend=frontend \
  --nofollow-import-to=pytest,_pytest,IPython,matplotlib,tkinter,app.tests \
  --assume-yes-for-downloads \
  --remove-output \
  desktop.py
cd ..
APP="build/out/desktop.app"
[ -d "$APP" ] && rm -rf "build/out/Notes Transcriber.app" && mv "$APP" "build/out/Notes Transcriber.app"
echo "Built: build/out/Notes Transcriber.app"
