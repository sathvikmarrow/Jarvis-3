"""Async worker pool.

Every page is its own task. Before each LLM call a task takes a slot from its job's semaphore
(PER_JOB_CONCURRENCY) and then from the global semaphore (GLOBAL_CONCURRENCY). Because a job can
only have M pages waiting on the global gate at a time, and asyncio semaphores wake waiters in
FIFO order, pages from different jobs interleave instead of one big PDF blocking everyone.

A page ends in exactly one final state: done, blank or failed. A job is complete only when all of
its pages are final, so a transcript can never silently stop part-way.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import Dict, List, Optional, Set, Tuple

from .config import Settings
from .llm import LLMProvider, PermanentLLMError, TransientLLMError
from .preprocess import render_page, render_tiles, split_vertically
from .prompt import NO_TEXT_SENTINEL, apply_spelling_fixes, build_proofread_message, build_user_message, clean_output
from .store import PAGE_ACTIVE, USAGE_KEYS, Job, JobStore

log = logging.getLogger("transcriber.worker")


class OutputTruncated(Exception):
    pass


class Pipeline:
    def __init__(self, store: JobStore, provider: LLMProvider, settings: Settings, backoff_base: float = 2.0):
        self.store = store
        self.provider = provider
        self.settings = settings
        self.backoff_base = backoff_base
        self._global_sem: Optional[asyncio.Semaphore] = None
        self._render_sem: Optional[asyncio.Semaphore] = None
        self._job_sems: Dict[str, asyncio.Semaphore] = {}
        self._page_tasks: Dict[Tuple[str, int], asyncio.Task] = {}
        self._tasks: Set[asyncio.Task] = set()

    # ---------- lifecycle ----------

    def start(self) -> None:
        """Call from inside the running event loop (FastAPI lifespan)."""
        self._global_sem = asyncio.Semaphore(self.settings.global_concurrency)
        self._render_sem = asyncio.Semaphore(2)

    async def stop(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def resume_unfinished_jobs(self) -> int:
        """After a restart, pick up jobs that were mid-way."""
        resumed = 0
        for job_id in self.store.all_job_ids():
            job = self.store.get(job_id)
            if job is None:
                continue
            status = job.state["status"]
            if status == "uploading":
                self.store.set_job_fields(job, status="failed", error="Server restarted during upload")
            elif status == "processing":
                for page in job.state["pages"]:
                    if page["status"] == "running":
                        page["status"] = "queued"
                self.start_job(job)
                resumed += 1
        return resumed

    def start_job(self, job: Job) -> None:
        self._spawn(self._prepare_and_schedule(job))

    def retry_page(self, job: Job, num: int) -> bool:
        if self._page_active(job.id, num):
            return False
        page = job.page(num)
        if not page["rendered"]:
            return False
        self.store.update_page(job, num, status="queued", attempts=0, error=None, warning=None, finish_reason=None)
        self._schedule_page(job, num)
        return True

    async def wait_for_job(self, job: Job) -> None:
        """Test helper: wait until no task of this job is running."""
        while True:
            pending = [t for (jid, _), t in self._page_tasks.items() if jid == job.id and not t.done()]
            prep = [t for t in self._tasks if getattr(t, "job_id", None) == job.id and not t.done()]
            if not pending and not prep:
                return
            await asyncio.gather(*pending, *prep, return_exceptions=True)

    # ---------- preprocessing ----------

    async def _prepare_and_schedule(self, job: Job) -> None:
        asyncio.current_task().job_id = job.id  # type: ignore[union-attr]
        try:
            for page in list(job.state["pages"]):
                num = page["num"]
                if not page["rendered"]:
                    async with self._render_sem:
                        image, hint, blank = await asyncio.to_thread(
                            render_page, job.pdf_path, num - 1, self.settings.render_dpi,
                            self.settings.image_format, self.settings.jpeg_quality,
                        )
                    job.page_image_path(num).write_bytes(image)
                    job.hint_path(num).write_text(hint, encoding="utf-8")
                    async with job.lock:
                        if blank:
                            self.store.save_result(job, num, "", rendered=True, status="blank")
                        else:
                            self.store.update_page(job, num, rendered=True)
                if job.page(num)["status"] in PAGE_ACTIVE:
                    self._schedule_page(job, num)
        except Exception as exc:  # noqa: BLE001 - surface any render failure on the job
            log.exception("Preprocessing failed for job %s", job.id)
            async with job.lock:
                self.store.set_job_fields(job, status="failed", error=f"Could not render PDF: {exc}")

    # ---------- per-page processing ----------

    def _schedule_page(self, job: Job, num: int) -> None:
        if self._page_active(job.id, num):
            return
        task = self._spawn(self._run_page(job, num))
        self._page_tasks[(job.id, num)] = task

    def _page_active(self, job_id: str, num: int) -> bool:
        task = self._page_tasks.get((job_id, num))
        return task is not None and not task.done()

    async def _run_page(self, job: Job, num: int) -> None:
        settings = self.settings
        image = job.page_image_path(num).read_bytes()
        hint = job.read_hint(num) if settings.use_text_layer_hint else ""
        split = settings.split_mode == "always"
        job_sem = self._job_sems.setdefault(job.id, asyncio.Semaphore(settings.per_job_concurrency))

        attempt = 0
        last_error = ""
        while attempt < settings.max_attempts:
            attempt += 1
            try:
                async with job_sem:
                    async with self._global_sem:
                        async with job.lock:
                            self.store.update_page(job, num, status="running", attempts=attempt, segments=2 if split else 1)
                        text, finish_reason, usage, warning = await self._transcribe_page(
                            image, hint, split, final_attempt=attempt >= settings.max_attempts
                        )
                        if settings.proofread and text:
                            text = await self._proofread(job, num, text, usage)
                async with job.lock:
                    self.store.save_result(
                        job, num, text, status="done", finish_reason=finish_reason,
                        warning=warning, error=None, usage=usage,
                    )
                return
            except OutputTruncated as exc:
                last_error = str(exc)
                if not split and settings.split_mode != "never":
                    split = True
                    attempt -= 1  # splitting is a change of strategy (happens once), not a failed attempt
                    async with job.lock:
                        self.store.update_page(job, num, status="queued", warning="Output was cut off; retrying in two halves")
                    continue
                async with job.lock:
                    self.store.update_page(
                        job, num, status="failed",
                        error=f"{last_error}. Raise LLM_MAX_OUTPUT_TOKENS and retry this page.",
                    )
                return
            except PermanentLLMError as exc:
                async with job.lock:
                    self.store.update_page(job, num, status="failed", error=str(exc)[:500])
                return
            except TransientLLMError as exc:
                last_error = str(exc)[:500]
                log.warning("Job %s page %d attempt %d: %s", job.id, num, attempt, last_error)
                if attempt >= settings.max_attempts:
                    break
                delay = self.backoff_base ** attempt + random.uniform(0, self.backoff_base / 2)
                if exc.retry_after:  # the API said how long to wait; respect it, within reason
                    delay = max(delay, min(exc.retry_after, 60.0))
                async with job.lock:
                    self.store.update_page(
                        job, num, status="queued", warning=f"Attempt {attempt} failed, retrying in {delay:.0f}s: {last_error[:160]}"
                    )
                await asyncio.sleep(delay)
            except Exception as exc:  # noqa: BLE001 - never leave a page stuck in "running"
                log.exception("Unexpected error on job %s page %d", job.id, num)
                last_error = f"{type(exc).__name__}: {exc}"[:500]
                break

        async with job.lock:
            self.store.update_page(job, num, status="failed", error=f"Gave up after {attempt} attempts. {last_error}")

    async def _transcribe_page(self, image: bytes, hint: str, split: bool, final_attempt: bool):
        if split:
            top, bottom = await asyncio.to_thread(split_vertically, image, self.settings.jpeg_quality)
            segments = [("top", top), ("bottom", bottom)]
        else:
            segments = [("full", image)]

        texts: List[str] = []
        usage = dict.fromkeys(USAGE_KEYS, 0)
        finish_reason = None
        for name, segment_image in segments:
            result = await self.provider.transcribe(segment_image, build_user_message(name, hint or None))
            for key in USAGE_KEYS:
                usage[key] += getattr(result, key)
            finish_reason = result.finish_reason
            if result.finish_reason == "length":
                raise OutputTruncated(f"Model output hit the {self.settings.max_output_tokens}-token limit")
            if result.finish_reason == "content_filter":
                raise TransientLLMError("Response blocked by content filter")
            raw = (result.text or "").strip()
            cleaned = clean_output(raw)
            if not cleaned and raw != NO_TEXT_SENTINEL:
                raise TransientLLMError("Model returned an empty response")
            if cleaned:
                texts.append(cleaned)

        text = "\n\n".join(texts)
        warning = None
        if hint and len(hint) > 200 and len(text) < 0.25 * len(hint):
            if not final_attempt:
                raise TransientLLMError(
                    f"Output looks incomplete ({len(text)} chars vs {len(hint)} chars of handwriting on the page)"
                )
            warning = "Output is much shorter than the page's handwriting. Please check this page."
        return text, finish_reason, usage, warning

    async def _proofread(self, job: Job, num: int, text: str, usage: Dict[str, int]) -> str:
        """Checks the transcription's spelling against zoomed tiles of the page. Never fails the page:
        if the check errors or returns nothing usable, the first-pass text is kept."""
        try:
            tiles = await asyncio.to_thread(
                render_tiles, job.pdf_path, num - 1, self.settings.proofread_dpi, self.settings.jpeg_quality
            )
            result = await self.provider.proofread(tiles, build_proofread_message(text))
            if result is None:
                return text
            for key in USAGE_KEYS:
                usage[key] += getattr(result, key)
            fixes = json.loads(result.text or "{}").get("fixes") or []
            text, applied = apply_spelling_fixes(text, fixes)
            if applied:
                log.info("Job %s page %d proofread: %s", job.id, num, "; ".join(applied))
        except Exception as exc:  # noqa: BLE001 - the proofread is optional
            log.warning("Job %s page %d proofread skipped: %s", job.id, num, exc)
        return text

    # ---------- helpers ----------

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task
