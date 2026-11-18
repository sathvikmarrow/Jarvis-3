"""FastAPI entry point: job API, server-sent progress events and the static frontend."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import PROJECT_ROOT, Settings, detect_provider, model_for, save_key, settings as default_settings
from .export import build_side_by_side_pdf
from .llm import LLMProvider, PermanentLLMError, TransientLLMError, make_provider
from .preprocess import image_mime, page_dimensions
from .store import Job, JobStore
from .worker import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("transcriber")

FRONTEND_DIR = Path(os.environ.get("TRANSCRIBER_FRONTEND_DIR", "").strip() or PROJECT_ROOT / "frontend")
UPLOAD_CHUNK = 1024 * 1024


class TextEdit(BaseModel):
    text: str


class ApiKey(BaseModel):
    key: str


def create_app(settings: Settings = default_settings, provider: Optional[LLMProvider] = None) -> FastAPI:
    store = JobStore(settings.data_dir)
    pipeline = Pipeline(store, provider or make_provider(settings), settings)

    async def cleanup_loop() -> None:
        while True:
            removed = store.cleanup_expired(settings.job_ttl_hours)
            if removed:
                log.info("Removed %d expired jobs", removed)
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipeline.start()
        resumed = pipeline.resume_unfinished_jobs()
        if resumed:
            log.info("Resumed %d unfinished jobs", resumed)
        log.info(
            "Provider=%s model=%s global_concurrency=%d per_job_concurrency=%d",
            settings.llm_provider, pipeline.provider.model, settings.global_concurrency, settings.per_job_concurrency,
        )
        cleaner = asyncio.create_task(cleanup_loop())
        yield
        cleaner.cancel()
        await pipeline.stop()

    app = FastAPI(title="Handwritten Notes Transcriber", lifespan=lifespan)
    app.state.store = store
    app.state.pipeline = pipeline

    def get_job(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    def check_page(job: Job, num: int) -> None:
        if not 1 <= num <= job.state["page_count"]:
            raise HTTPException(404, "Page not found")

    @app.middleware("http")
    async def no_cache_api(request: Request, call_next):
        response = await call_next(request)
        if "cache-control" not in response.headers:
            # API data must never be cached; frontend files are revalidated on every load (cheap 304s),
            # so a browser never keeps running an old app.js after the frontend changes
            response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
        return response

    @app.get("/api/info")
    async def info():
        current = pipeline.settings
        return {
            "provider": current.llm_provider,
            "model": pipeline.provider.model,
            "global_concurrency": current.global_concurrency,
            "per_job_concurrency": current.per_job_concurrency,
            "max_upload_mb": current.max_upload_mb,
            "needs_key": current.needs_key,
            # never the key itself: only its last 4 characters, so the user can tell which key is in use
            "key_hint": None if current.needs_key else current.llm_api_key[-4:],
            "can_quit": callable(getattr(app.state, "quit", None)),
        }

    @app.post("/api/key")
    async def set_key(body: ApiKey):
        """Checks a key with a free API call, saves it on this computer and switches to it at once."""
        key = body.key.strip()
        if not key or any(ch.isspace() for ch in key):
            raise HTTPException(400, "Paste the whole API key, with no spaces.")
        try:
            provider_name = detect_provider(key)
        except ValueError:
            raise HTTPException(400, "This does not look like an OpenAI (sk-...), Gemini (AIza... / AQ....) or Claude (sk-ant-...) key.")
        candidate = dataclasses.replace(
            pipeline.settings, llm_provider=provider_name, llm_api_key=key, llm_model=model_for(provider_name), llm_base_url=None
        )
        provider = make_provider(candidate)
        try:
            await provider.check_key()
        except PermanentLLMError as exc:
            raise HTTPException(400, str(exc))
        except TransientLLMError as exc:
            raise HTTPException(502, f"{exc}. Check the internet connection and try again.")
        save_key(candidate.data_dir, key)
        pipeline.settings = candidate
        pipeline.provider = provider
        log.info("API key updated: provider=%s model=%s", provider_name, provider.model)
        return await info()

    @app.post("/api/quit")
    async def quit_app():
        """Only in the packaged Mac app, which has no window to close: stops the local server."""
        stop = getattr(app.state, "quit", None)
        if not callable(stop):
            raise HTTPException(404, "Not available")
        asyncio.get_running_loop().call_later(0.5, stop)
        return {"quitting": True}

    @app.post("/api/jobs")
    async def create_job(file: UploadFile = File(...)):
        filename = Path(file.filename or "upload.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Please upload a PDF file")
        if pipeline.settings.needs_key:
            raise HTTPException(400, "Enter your API key first.")

        job = store.create_job(filename, pipeline.provider.model)
        limit = settings.max_upload_mb * 1024 * 1024
        size = 0
        try:
            with job.pdf_path.open("wb") as out:
                while True:
                    chunk = await file.read(UPLOAD_CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
                    out.write(chunk)
            try:
                dims = await asyncio.to_thread(page_dimensions, job.pdf_path)
            except Exception:
                raise HTTPException(400, "This file could not be opened as a PDF")
            if not dims:
                raise HTTPException(400, "The PDF has no pages")
        except HTTPException:
            store.delete(job.id)
            raise

        async with job.lock:
            store.init_pages(job, dims)
        pipeline.start_job(job)
        return store.job_view(job)

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str):
        return store.job_view(get_job(job_id))

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str):
        get_job(job_id)
        store.delete(job_id)
        return {"deleted": job_id}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request):
        job = get_job(job_id)
        queue = store.subscribe(job)

        async def stream():
            try:
                yield _sse({"type": "snapshot", "job": store.job_view(job)})
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    yield _sse(event)
            finally:
                store.unsubscribe(job, queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/pages/{num}/image")
    async def page_image(job_id: str, num: int):
        job = get_job(job_id)
        check_page(job, num)
        path = job.page_image_path(num)
        if not path.exists():
            raise HTTPException(404, "Page not rendered yet")
        return FileResponse(path, media_type=image_mime(path.read_bytes()[:8]), headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/jobs/{job_id}/pages/{num}/retry")
    async def retry_page(job_id: str, num: int):
        job = get_job(job_id)
        check_page(job, num)
        async with job.lock:
            accepted = pipeline.retry_page(job, num)
        if not accepted:
            raise HTTPException(409, "This page is already being processed")
        return store.page_view(job, num)

    @app.post("/api/jobs/{job_id}/retry-failed")
    async def retry_failed(job_id: str):
        job = get_job(job_id)
        async with job.lock:
            failed = [p["num"] for p in job.state["pages"] if p["status"] == "failed"]
            retried = [num for num in failed if pipeline.retry_page(job, num)]
        return {"retried": retried}

    @app.put("/api/jobs/{job_id}/pages/{num}/text")
    async def edit_page(job_id: str, num: int, body: TextEdit):
        job = get_job(job_id)
        check_page(job, num)
        async with job.lock:
            store.save_edit(job, num, body.text)
        return store.page_view(job, num)

    @app.get("/api/jobs/{job_id}/download")
    async def download(job_id: str, format: str = "txt"):
        job = get_job(job_id)
        stem = Path(job.state["filename"]).stem
        transcript = store.assemble_transcript(job)
        headers = {}
        if format == "json":
            body = {
                "response": transcript.strip(),
                "file": job.state["filename"],
                "model": job.state["model"],
                "pages": [{"page": p["num"], "status": p["status"], "text": job.read_text(p["num"])} for p in job.state["pages"]],
            }
            headers["Content-Disposition"] = f'attachment; filename="{stem}_full.json"'
            return JSONResponse(body, headers=headers)
        if format == "pdf":
            pages = [
                {
                    "num": p["num"],
                    "status": p["status"],
                    "error": p.get("error"),
                    "text": job.read_text(p["num"]),
                    "image": job.page_image_path(p["num"]).read_bytes() if job.page_image_path(p["num"]).exists() else None,
                }
                for p in job.state["pages"]
            ]
            title = f"{job.state['filename']}  ·  {job.state['model']}"
            data = await asyncio.to_thread(build_side_by_side_pdf, pages, title)
            model = re.sub(r"[^A-Za-z0-9.-]+", "_", job.state["model"]).strip("_")  # tells apart runs of one PDF
            headers["Content-Disposition"] = f'attachment; filename="{stem}_{model}_comparison.pdf"'
            return Response(data, media_type="application/pdf", headers=headers)
        if format not in ("txt", "md"):
            raise HTTPException(400, "format must be pdf, txt, md or json")
        headers["Content-Disposition"] = f'attachment; filename="{stem}_full.{format}"'
        media = "text/markdown" if format == "md" else "text/plain"
        return PlainTextResponse(transcript, media_type=f"{media}; charset=utf-8", headers=headers)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


app = create_app()
