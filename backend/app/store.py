"""Per-job storage. Everything a job produces lives under DATA_DIR/{job_id}/ and nowhere else.

    {job_id}/
        source.pdf
        status.json            job + per-page state (atomic writes)
        pages/p001.jpg         rendered page images
        hints/p001.txt         GoodNotes text layer (may be empty)
        results/p001.txt       model output
        results/p001.edited.txt  user edits (take precedence over model output)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")

PAGE_ACTIVE = ("queued", "running")
PAGE_FINAL = ("done", "failed", "blank")
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens")


def _now() -> float:
    return time.time()


class Job:
    def __init__(self, root: Path, state: Dict[str, Any]):
        self.root = root
        self.state = state
        self.lock = asyncio.Lock()
        self.subscribers: Set[asyncio.Queue] = set()

    @property
    def id(self) -> str:
        return self.state["job_id"]

    @property
    def pdf_path(self) -> Path:
        return self.root / "source.pdf"

    def page_image_path(self, num: int) -> Path:
        return self.root / "pages" / f"p{num:03d}.jpg"

    def hint_path(self, num: int) -> Path:
        return self.root / "hints" / f"p{num:03d}.txt"

    def result_path(self, num: int, edited: bool = False) -> Path:
        suffix = ".edited.txt" if edited else ".txt"
        return self.root / "results" / f"p{num:03d}{suffix}"

    def page(self, num: int) -> Dict[str, Any]:
        return self.state["pages"][num - 1]

    def read_text(self, num: int) -> str:
        for path in (self.result_path(num, edited=True), self.result_path(num)):
            if path.exists():
                return path.read_text(encoding="utf-8")
        return ""

    def read_hint(self, num: int) -> str:
        path = self.hint_path(num)
        return path.read_text(encoding="utf-8") if path.exists() else ""


class JobStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: Dict[str, Job] = {}

    # ---------- lifecycle ----------

    def create_job(self, filename: str, model: str) -> Job:
        job_id = uuid.uuid4().hex
        root = self.data_dir / job_id
        for sub in ("pages", "hints", "results"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        state = {
            "job_id": job_id,
            "filename": filename,
            "model": model,
            "status": "uploading",
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
            "page_count": 0,
            "pages": [],
        }
        job = Job(root, state)
        self._jobs[job_id] = job
        self._persist(job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        if not JOB_ID_RE.match(job_id or ""):
            return None
        job = self._jobs.get(job_id)
        if job is not None:
            return job
        status_file = self.data_dir / job_id / "status.json"
        if not status_file.exists():
            return None
        state = json.loads(status_file.read_text(encoding="utf-8"))
        job = Job(self.data_dir / job_id, state)
        self._jobs[job_id] = job
        return job

    def all_job_ids(self) -> List[str]:
        return [p.name for p in self.data_dir.iterdir() if p.is_dir() and JOB_ID_RE.match(p.name)]

    def delete(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        if JOB_ID_RE.match(job_id):
            shutil.rmtree(self.data_dir / job_id, ignore_errors=True)

    def cleanup_expired(self, ttl_hours: int) -> int:
        cutoff = _now() - ttl_hours * 3600
        removed = 0
        for job_id in self.all_job_ids():
            status_file = self.data_dir / job_id / "status.json"
            try:
                mtime = status_file.stat().st_mtime
            except FileNotFoundError:
                mtime = 0
            job = self._jobs.get(job_id)
            if mtime < cutoff and (job is None or not job.subscribers):
                self.delete(job_id)
                removed += 1
        return removed

    # ---------- mutations (callers hold job.lock) ----------

    def init_pages(self, job: Job, page_dims: List[Dict[str, float]]) -> None:
        job.state["page_count"] = len(page_dims)
        job.state["pages"] = [
            {
                "num": i + 1,
                "status": "queued",
                "rendered": False,
                "width": dims["width"],
                "height": dims["height"],
                "attempts": 0,
                "segments": 1,
                "finish_reason": None,
                "warning": None,
                "error": None,
                "edited": False,
                "usage": dict.fromkeys(USAGE_KEYS, 0),
            }
            for i, dims in enumerate(page_dims)
        ]
        job.state["status"] = "processing"
        self._commit(job, {"type": "job"})

    def set_job_fields(self, job: Job, **fields: Any) -> None:
        job.state.update(fields)
        self._commit(job, {"type": "job"})

    def update_page(self, job: Job, num: int, **fields: Any) -> None:
        job.page(num).update(fields)
        self._refresh_job_status(job)
        self._commit(job, {"type": "page", "num": num})

    def save_result(self, job: Job, num: int, text: str, **fields: Any) -> None:
        self._write_atomic(job.result_path(num), text)
        edited = job.result_path(num, edited=True)
        if edited.exists():
            edited.unlink()
        fields["edited"] = False
        self.update_page(job, num, **fields)

    def save_edit(self, job: Job, num: int, text: str) -> None:
        self._write_atomic(job.result_path(num, edited=True), text)
        self.update_page(job, num, edited=True)

    # ---------- views ----------

    def page_view(self, job: Job, num: int) -> Dict[str, Any]:
        view = dict(job.page(num))
        view["text"] = job.read_text(num)
        return view

    def job_view(self, job: Job, include_pages: bool = True) -> Dict[str, Any]:
        view = {k: v for k, v in job.state.items() if k != "pages"}
        pages = job.state["pages"]
        view["counts"] = {
            s: sum(1 for p in pages if p["status"] == s) for s in ("queued", "running", "done", "failed", "blank")
        }
        view["rendered"] = sum(1 for p in pages if p["rendered"])
        # .get: jobs saved before cached/reasoning tokens were recorded have only the first two keys
        view["usage"] = {key: sum(p["usage"].get(key, 0) for p in pages) for key in USAGE_KEYS}
        if include_pages:
            view["pages"] = [self.page_view(job, p["num"]) for p in pages]
        return view

    def assemble_transcript(self, job: Job) -> str:
        parts = []
        for p in job.state["pages"]:
            parts.append(f"--- PAGE {p['num']} ---\n\n{job.read_text(p['num']).strip()}\n")
        return "\n".join(parts).strip() + "\n"

    # ---------- events ----------

    def subscribe(self, job: Job) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        job.subscribers.add(queue)
        return queue

    def unsubscribe(self, job: Job, queue: asyncio.Queue) -> None:
        job.subscribers.discard(queue)

    def _publish(self, job: Job, event: Dict[str, Any]) -> None:
        if event["type"] == "page":
            payload = {"type": "page", "page": self.page_view(job, event["num"]), "job": self.job_view(job, False)}
        else:
            payload = {"type": "job", "job": self.job_view(job, False)}
        for queue in list(job.subscribers):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                job.subscribers.discard(queue)

    # ---------- internals ----------

    def _refresh_job_status(self, job: Job) -> None:
        if job.state["status"] in ("uploading", "failed"):
            return
        pages = job.state["pages"]
        if any(p["status"] in PAGE_ACTIVE for p in pages) or not all(p["rendered"] for p in pages):
            job.state["status"] = "processing"
        elif any(p["status"] == "failed" for p in pages):
            job.state["status"] = "completed_with_errors"
        else:
            job.state["status"] = "completed"

    def _commit(self, job: Job, event: Dict[str, Any]) -> None:
        job.state["updated_at"] = _now()
        self._persist(job)
        self._publish(job, event)

    def _persist(self, job: Job) -> None:
        self._write_atomic(job.root / "status.json", json.dumps(job.state, indent=1))

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
