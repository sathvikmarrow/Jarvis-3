"""Entry point of the packaged Mac app (Notes Transcriber.app).

Double-clicking the app runs this: it starts the transcriber on this computer only (127.0.0.1) and opens it
in the default browser. No API key is bundled: the first time, the page asks for the user's own key and saves
it in ~/Library/Application Support/Notes Transcriber/. Opening the app again while it runs just reopens the page.
The app has no window, so it is stopped with the "Quit app" button on the page.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "Notes Transcriber"
PREFERRED_PORT = 8765
HOME = Path.home() / "Library" / "Application Support" / APP_NAME
BUNDLE_DIR = Path(__file__).resolve().parent

# The tuned settings from the project's .env (everything except the key). The app never reads a .env file.
DEFAULTS = {
    "LLM_PROVIDER": "auto",
    "OPENAI_MODEL": "gpt-5.5",
    "GEMINI_MODEL": "gemini-3.5-flash",
    "CLAUDE_MODEL": "claude-opus-5-5",
    "LLM_REASONING_EFFORT": "medium",
    "LLM_MAX_OUTPUT_TOKENS": "16000",
    "LLM_IMAGE_DETAIL": "original",
    "LLM_TIMEOUT_S": "180",
    "GLOBAL_CONCURRENCY": "6",
    "PER_JOB_CONCURRENCY": "3",
    "MAX_ATTEMPTS": "3",
    "RENDER_DPI": "300",
    "IMAGE_FORMAT": "jpeg",
    "JPEG_QUALITY": "90",
    "SPLIT_MODE": "auto",
    "USE_TEXT_LAYER_HINT": "false",
    "PROOFREAD": "false",
    "PROOFREAD_DPI": "400",
    "MAX_UPLOAD_MB": "200",
    "JOB_TTL_HOURS": "72",
}


def _running_url():
    """The address of an already running copy of the app, if there is one."""
    try:
        port = json.loads((HOME / "server.json").read_text())["port"]
        url = f"http://127.0.0.1:{port}/"
        with urllib.request.urlopen(url + "api/info", timeout=1) as response:
            if response.status == 200:
                return url
    except Exception:  # noqa: BLE001 - no running copy
        pass
    return None


def _free_port() -> int:
    for port in (PREFERRED_PORT, 0):  # a fixed port keeps the browser tab's address stable between launches
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn does, so a just-closed port counts as free
            try:
                sock.bind(("127.0.0.1", port))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port")


def main() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    url = _running_url()
    if url:
        webbrowser.open(url)
        return

    # A .app has no terminal: keep a log the user can send when something goes wrong
    log = open(HOME / "app.log", "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = log

    os.environ["TRANSCRIBER_HOME"] = str(HOME)
    os.environ["DATA_DIR"] = str(HOME / "jobs")
    frontend = BUNDLE_DIR / "frontend"  # inside the .app; when run from source it is the project's frontend/
    os.environ["TRANSCRIBER_FRONTEND_DIR"] = str(frontend if frontend.is_dir() else BUNDLE_DIR.parent / "frontend")
    for name in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        os.environ.pop(name, None)  # only the key saved by the app is used
    for name, value in DEFAULTS.items():
        os.environ[name] = value

    import uvicorn

    from app.main import app  # imported after the environment above is set

    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False))
    app.state.quit = lambda: setattr(server, "should_exit", True)

    def open_browser() -> None:
        for _ in range(200):
            if server.started:
                (HOME / "server.json").write_text(json.dumps({"port": port}))
                webbrowser.open(url)
                return
            time.sleep(0.05)

    threading.Thread(target=open_browser, daemon=True).start()
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {APP_NAME} starting on {url}")
    try:
        server.run()
    finally:
        try:
            (HOME / "server.json").unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
