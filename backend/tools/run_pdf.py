"""Transcribe one PDF from the command line through the same pipeline the web app uses.

The job is saved in the normal data folder, so it can be opened in the UI afterwards (http://localhost:8080/#job=<id>).
Settings come from .env and can be overridden per run with environment variables, e.g.:

    cd backend
    LLM_REASONING_EFFORT=low USE_TEXT_LAYER_HINT=false ../.venv/bin/python tools/run_pdf.py notes.pdf "low, no hint"

Note: a server that is already running caches jobs it has opened, so open the job only after this run has finished.
"""
import asyncio
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the backend folder, so "app" imports work
from app.config import settings  # noqa: E402
from app.llm import make_provider  # noqa: E402
from app.preprocess import page_dimensions  # noqa: E402
from app.store import JobStore  # noqa: E402
from app.worker import Pipeline  # noqa: E402


async def main(pdf: Path, label: str) -> None:
    store = JobStore(settings.data_dir)
    provider = make_provider(settings)
    pipeline = Pipeline(store, provider, settings)
    pipeline.start()
    job = store.create_job(pdf.name, f"{provider.model} ({label})" if label else provider.model)
    shutil.copyfile(pdf, job.pdf_path)
    async with job.lock:
        store.init_pages(job, page_dimensions(job.pdf_path))
    print(f"[{label}] job {job.id} provider={settings.llm_provider} model={provider.model} "
          f"effort={settings.reasoning_effort} hint={settings.use_text_layer_hint}", flush=True)
    t0 = time.time()
    pipeline.start_job(job)
    await asyncio.sleep(0.1)  # let the preparation task start and tag itself with the job id
    await pipeline.wait_for_job(job)
    print(f"[{label}] finished in {time.time() - t0:.0f}s", flush=True)
    for page in job.state["pages"]:
        print(f"[{label}] page {page['num']}: {page['status']} attempts={page.get('attempts')} usage={page.get('usage')} "
              f"error={(page.get('error') or '')[:200]}", flush=True)
    await pipeline.stop()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else ""))
