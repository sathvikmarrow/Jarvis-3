# Notes Transcriber

A self-hosted web service that converts handwritten GoodNotes PDFs into InDesign-ready plain text using a
vision LLM. Users upload a PDF in the browser; every page is transcribed by an independent, stateless LLM
call; results stream back page by page next to the original page, where they can be reviewed, edited,
retried and downloaded.

It replaces a manual workflow: converting PDFs to images by hand, pasting three pages at a time into a
shared chat, and re-prompting when output was cut off. The replacement is an automated pipeline with
per-job isolation, fair scheduling across concurrent users, automatic retry and recovery, and live
progress.

**Key properties**

- **Per-page, stateless LLM calls:** no chat history or shared context, so pages from different users or
  PDFs cannot contaminate each other.
- **Two-level admission control:** a global concurrency cap protects the provider rate limit, and a per-job
  cap stops one large PDF from starving other users.
- **Guaranteed termination:** every page ends in exactly one final state (`done`, `blank` or `failed`). A
  job is reported complete only when all its pages are final.
- **Crash-safe state:** job state is persisted atomically after every transition, and unfinished jobs resume
  on restart.
- **Real-time progress** over Server-Sent Events, scoped per job.
- **Provider-agnostic:** OpenAI (default), Gemini, Claude, or any OpenAI-compatible server (vLLM), selected by
  configuration with no code change.
- **Server-side secrets:** the API key exists only in the server's environment. No endpoint can read or
  change it.

---

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Request lifecycle](#request-lifecycle)
4. [Concurrency model](#concurrency-model)
5. [State and storage](#state-and-storage)
6. [LLM integration](#llm-integration)
7. [Failure handling](#failure-handling)
8. [Isolation and security](#isolation-and-security)
9. [Capacity and performance](#capacity-and-performance)
10. [Scaling path](#scaling-path)
11. [Design decisions and tuning](#design-decisions-and-tuning)
12. [Output format](#output-format)
13. [API reference](#api-reference)
14. [Configuration](#configuration)
15. [Project layout](#project-layout)
16. [Testing](#testing)
17. [Known limitations](#known-limitations)

---

## Quick start

Requires Python 3.9+.

```bash
cp .env.example .env      # set LLM_API_KEY (OpenAI sk-..., Gemini AIza..., or Claude sk-ant-...)
./run.sh                  # http://localhost:8080
```

- **First run:** creates `.venv` and installs `backend/requirements.txt`.
- **No key:** set `LLM_PROVIDER=mock` to try the UI without a key or any API cost.
- **Port:** use `PORT=9000 ./run.sh` to change it.
- **Network access:** `run.sh` binds to `0.0.0.0`, so other machines on the network can use
  `http://<server-ip>:8080`.
- **Single worker:** it runs **one Uvicorn worker on purpose**, because the scheduler (queues and
  semaphores) lives in-process. See [Scaling path](#scaling-path).
- **API key:** configured only on the server (`LLM_API_KEY` in `.env`). To rotate it, edit `.env` and
  restart.

---

## Architecture

```mermaid
flowchart LR
    subgraph CLIENT ["Browser (frontend/)"]
        UI["Static HTML/CSS/JS<br/>upload, page viewer,<br/>editor, downloads"]
    end

    subgraph SERVER ["Single FastAPI process (Uvicorn, asyncio)"]
        direction LR
        API["HTTP API<br/>main.py"]
        SSE["SSE stream<br/>per-job subscriber queues"]
        PIPE["Pipeline / scheduler<br/>worker.py<br/>one asyncio task per page"]
        SEM["Admission control<br/>per-job semaphore (3)<br/>global semaphore (6)"]
        PRE["Preprocessing<br/>preprocess.py<br/>PyMuPDF, Pillow, NumPy"]
        PROV["Provider adapters<br/>llm.py<br/>OpenAI, Gemini, Claude, vLLM, mock"]
        STORE["JobStore<br/>store.py<br/>state + events"]
        EXP["Exporter<br/>export.py"]
    end

    subgraph DISK ["Local disk: DATA_DIR/job_id/"]
        FS["source.pdf, status.json<br/>pages/, hints/, results/"]
    end

    LLM[("LLM provider API")]

    UI -- "REST: upload, edit, retry, download" --> API
    SSE -- "text/event-stream" --> UI
    API --> STORE
    API --> PIPE
    API --> EXP
    PIPE --> PRE
    PIPE --> SEM --> PROV
    PROV -- "HTTPS, one page per request" --> LLM
    PIPE --> STORE
    STORE --> FS
    STORE --> SSE
    EXP --> FS
```

| Component | Responsibility |
|---|---|
| **HTTP API** (`main.py`) | Upload (streamed to disk), job and page reads, edit, retry, downloads, SSE endpoint, static frontend, hourly TTL cleanup. |
| **Pipeline** (`worker.py`) | Renders pages, spawns one task per page, enforces admission control, classifies outcomes, retries with backoff, splits truncated pages. |
| **Preprocessing** (`preprocess.py`) | PDF to JPEG at 300 DPI, text-layer extraction, blank-page detection, splitting a page at its emptiest row. |
| **Provider adapters** (`llm.py`) | One interface: `transcribe(image, text) -> LLMResult`. Each adapter maps its SDK's errors to `TransientLLMError` (retry) or `PermanentLLMError` (fail fast) and normalises `finish_reason`. |
| **JobStore** (`store.py`) | Owns job state: atomic persistence, per-job locks, derived counts and token usage, publish/subscribe for live events. |
| **Exporter** (`export.py`) | Builds the side-by-side Comparison PDF. Long text flows into columns or continuation sheets instead of shrinking. |
| **Prompt** (`prompt.py`) | The system prompt (formatting and deletion rules), segment notes for split pages, and `clean_output` post-processing. |

**Stack:**
- **Server:** Python, FastAPI, Uvicorn, asyncio.
- **PDF and images:** PyMuPDF, Pillow, NumPy.
- **LLM clients:** the OpenAI and Anthropic SDKs, and httpx for Gemini's REST API.
- **Frontend:** vanilla JavaScript using `EventSource`.

There is no build step, database or external broker.

---

## Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as FastAPI
    participant S as JobStore (disk)
    participant P as Pipeline
    participant L as LLM API

    B->>A: POST /api/jobs (multipart PDF)
    A->>S: create job (uuid4), stream PDF to source.pdf (1 MB chunks, size cap)
    A->>S: count pages, init page list (all queued), status processing
    A->>P: start_job(job)
    A-->>B: 200 job view (job_id, page_count)
    B->>A: GET /api/jobs/:id/events (SSE)
    A-->>B: snapshot event

    loop every page (render concurrency 2)
        P->>S: render page to pages/pNNN.jpg, text layer to hints/
        P->>P: spawn page task (skipped if blank)
    end

    par up to 3 pages of this job, 6 pages server-wide
        P->>S: page status running
        P->>L: system prompt + one page image
        L-->>P: text, finish_reason, token usage
        P->>S: results/pNNN.txt, page status done
        S-->>B: page event (via this job's SSE queue)
    end

    S-->>B: job event: completed or completed_with_errors
    B->>A: GET /api/jobs/:id/download?format=pdf|txt|md|json
```

### Page state machine

```mermaid
stateDiagram-v2
    [*] --> queued: upload parsed
    queued --> blank: no ink and no text layer
    queued --> running: slot acquired (job, then global)
    running --> done: text returned
    running --> queued: transient error, backoff
    running --> queued: output truncated, split into halves (once)
    running --> failed: permanent error or attempts exhausted
    failed --> queued: user retry
    done --> queued: user retry
    done --> done: user edit (pNNN.edited.txt)
    blank --> [*]
    done --> [*]
    failed --> [*]
```

Job status is derived from the page states after every change:

1. `processing` while any page is `queued` or `running`, or not yet rendered;
2. otherwise `completed_with_errors` if any page `failed`;
3. otherwise `completed`.

---

## Concurrency model

Everything runs on a single asyncio event loop. CPU-bound work (PDF rendering, image encoding, PDF export)
is offloaded with `asyncio.to_thread`, so the loop stays responsive.

| Gate | Default | Scope | Purpose |
|---|---|---|---|
| Render semaphore | 2 | Server | Bounds CPU and memory spent rasterising pages. |
| Per-job semaphore | `PER_JOB_CONCURRENCY=3` | One job | Caps how much of the global capacity one PDF can hold. |
| Global semaphore | `GLOBAL_CONCURRENCY=6` | Server | Caps in-flight LLM requests to stay inside the provider's rate limit. |

- **Fairness.** A page task acquires its job semaphore *before* the global one, so each job has at most 3
  pages contending for the 6 global slots. asyncio semaphores wake waiters in FIFO order, so pages from
  different jobs interleave. A user who uploads after a 200-page PDF starts seeing results within about a
  minute, instead of waiting for the large job to drain.
- **Idempotent scheduling.** Page tasks are registered under `(job_id, page_num)`. Scheduling a page that
  already has a live task does nothing, so a page is never transcribed twice at once. The retry endpoints
  return `409` if the page is in flight.
- **Consistency.** Each job has an `asyncio.Lock`. Every state change (status change, result write, edit)
  happens under it and is followed by an atomic persist and an event publish. Concurrent page completions
  of the same job cannot lose updates.
- **Backoff releases capacity.** Retry sleeps happen *outside* both semaphores, so a page waiting to retry
  does not hold a slot that other users' pages could use.

---

## State and storage

### Data model

All state for a job is one JSON document. It is kept in memory and written to `status.json` after every
transition. The page list is a list of dictionaries, one per page, in page order:

```json
{
  "job_id": "6e29643f0e9e45fa91e5780591273f62",
  "filename": "Obstetrics Part 2.pdf",
  "model": "gpt-5.5",
  "status": "processing",
  "error": null,
  "created_at": 1765190000.0,
  "updated_at": 1765190042.5,
  "page_count": 15,
  "pages": [
    {
      "num": 1, "status": "done", "rendered": true, "attempts": 1, "segments": 1,
      "finish_reason": "stop", "warning": null, "error": null, "edited": false,
      "width": 595.0, "height": 842.0,
      "usage": {"prompt_tokens": 13845, "completion_tokens": 2580, "cached_tokens": 1792, "reasoning_tokens": 2150}
    }
  ]
}
```

Progress counters (`queued`, `running`, `done`, `failed`, `blank`), the rendered count and total token usage
are **derived** from this list on read (`JobStore.job_view`). They are never stored separately, so they
can't drift out of step.

### On-disk layout

```
DATA_DIR/<job_id>/
├── source.pdf                 uploaded file, streamed to disk
├── status.json                job + page state (atomic write: temp file + os.replace)
├── pages/p001.jpg             rendered page: the exact image sent to the LLM and shown in the UI
├── hints/p001.txt             PDF text layer: used for blank detection, optionally sent as a hint
└── results/
    ├── p001.txt               cleaned model output
    └── p001.edited.txt        reviewer's edit: takes precedence; the model output is never overwritten
```

### Why no database

Access is purely by job ID, there are no cross-job queries, and each job's state is a small document. On a
single node, a directory per job with atomic writes already gives what matters here:
- durability across restarts;
- isolation between jobs;
- trivial cleanup.

That avoids running a database. Files are stored **on the server**, not on users' machines.

### Lifecycle

- **Restart recovery:** on startup, jobs in `processing` resume.
  - Pages that were `running` are reset to `queued`.
  - Pages that were already rendered are not rendered again.
  - Jobs interrupted mid-upload are marked `failed`.
- **Retention:** an hourly loop deletes jobs older than `JOB_TTL_HOURS` (72 h). Jobs that still have an open
  SSE connection are skipped.
- **Upload validation:**
  - `.pdf` only;
  - streamed in 1 MB chunks, with a `MAX_UPLOAD_MB` cap (`413` if exceeded);
  - must open in PyMuPDF and have at least one page.

  On any failure the job folder is deleted.

---

## LLM integration

**Request shape.** One page per request: the system prompt, a short segment note ("one complete page", or
"top/bottom half"), and one image. There is no conversation history. The request carries no job ID, user ID
or page number.

Default OpenAI parameters:

| Parameter | Value |
|---|---|
| API | Chat Completions |
| Model | `gpt-5.5` |
| `reasoning_effort` | `medium` |
| `max_completion_tokens` | `16000` (includes reasoning tokens) |
| Image | 300 DPI JPEG (quality 90), `detail: original` |
| Timeout | 180 s. SDK retries are disabled (`max_retries=0`), so every retry is owned and recorded by the pipeline. |

**Matching responses to pages.** Each page is its own coroutine, `_run_page(job, num)`. It awaits its own
HTTPS request, and the response comes back on that request. When the `await` resumes, `job` and `num` are
still local variables, so the result is written straight into that job's folder. No identifiers are sent to
the provider and no lookup table is needed.

**Prompt caching:**
- **OpenAI:** requests carry a stable `prompt_cache_key`, derived from a hash of the system prompt, so they
  are routed to the same cache.
- **Claude:** the system prompt is marked with `cache_control`.
- **Gemini:** uses implicit caching.

Cached and reasoning token counts are recorded per page.

**Provider abstraction.** The provider is chosen from the key prefix (`LLM_PROVIDER=auto`) or set explicitly.
Each adapter normalises:
- completion reasons to `stop`, `length` or `content_filter`;
- errors to transient (retry) or permanent (fail fast).

The pipeline itself doesn't depend on any provider.

---

## Failure handling

| Condition | Classification | Behaviour |
|---|---|---|
| 429 rate limit, timeout, connection error, 5xx, empty response, content filter | Transient | Retry with exponential backoff and jitter, up to `MAX_ATTEMPTS=3` attempts in total |
| `Retry-After` header present | Transient | Wait `max(backoff, Retry-After)`, capped at 60 s |
| Other 4xx: bad key, bad request, unknown model; 429 with *insufficient quota* | Permanent | Fail the page immediately, because waiting would not help |
| `finish_reason == "length"` (output truncated) | Change of strategy | Split the page at its emptiest row near the middle, transcribe the top and bottom separately, and join them. Happens once and does not use up an attempt |
| Truncated again after splitting | Permanent | Page `failed`, with guidance to raise `LLM_MAX_OUTPUT_TOKENS` |
| Unexpected exception | Defensive | Page `failed`, so a page can never be left stuck in `running` |

**Backoff schedule:** `delay = 2^attempt + U(0, 1)` seconds.

| After attempt | Wait before the next attempt |
|---|---|
| 1 | ~2–3 s |
| 2 | ~4–5 s |
| 3 | Page marked `failed`, with a one-click retry in the UI |

The jitter stops several pages that hit a rate limit together from all retrying at the same instant. Every
attempt updates the page's `attempts`, `status` and `warning` fields; these are persisted, pushed to the UI
and logged.

---

## Isolation and security

- **Everything is scoped to the job:**
  - each upload gets a `uuid4` job ID (122 random bits), and every endpoint is keyed by it;
  - IDs are validated against `^[0-9a-f]{32}$` before the filesystem is touched, which rules out path
    traversal;
  - there is no endpoint that lists jobs.
- **No data flows between users:**
  - each LLM request contains exactly one page;
  - results are written only into the owning job's folder;
  - transcripts are assembled only from that folder;
  - live events are published only to that job's subscriber queues, and each browser subscribes only to
    `/api/jobs/{its_id}/events`.
- **Secrets stay on the server:**
  - the provider key is read only from the environment or `.env`;
  - no endpoint accepts a key, and `/api/info` exposes only a `needs_key` true/false flag;
  - without a key, uploads are refused with `503`.
- **Bounded resources:**
  - upload size cap;
  - render concurrency of 2;
  - bounded SSE queues: 1,000 events, and slow consumers are dropped;
  - SSE heartbeat every 15 s;
  - TTL cleanup.
- **Caching headers:** API responses are `no-store`; frontend assets are revalidated on every load.

Access control is by **capability URL**: anyone who has a job's link can open it. This suits a trusted
private network; see [Known limitations](#known-limitations).

---

## Capacity and performance

Measured on 42 real handwritten pages with the default configuration:

| Metric | Value |
|---|---|
| Input tokens per page | ~13,845 (image ~10.3k + prompt ~3.5k) |
| Output tokens per page | ~2,580 (~2,150 reasoning + ~430 transcript) |
| Latency per page | ~45–60 s (reasoning model, medium effort) |
| Throughput at `GLOBAL_CONCURRENCY=6` | ~6–8 pages/min, ~100–130k tokens/min |
| 10-page PDF | ~165k tokens in total |

**Concurrent users.** There is no hard cap on users or uploads: jobs are accepted immediately and their pages
queue. Throughput is limited by `GLOBAL_CONCURRENCY`. For example, 10 users uploading 15 pages each (150
pages) finish in roughly 20–25 minutes, and every user gets their first pages within about a minute.

**Tuning:**
- **`GLOBAL_CONCURRENCY`:** raise it to match the provider account's RPM/TPM tier. Throughput scales
  roughly linearly until the provider's rate limit is reached.
- **`PER_JOB_CONCURRENCY`:** trades the speed of a single job against fairness between jobs.

---

## Scaling path

The current design is deliberately single-node: one process owns the scheduler, the job cache and the SSE
fan-out. Each part has a direct replacement for when horizontal scale is needed. The module boundaries
keep each change local: `store.py` for state, `worker.py` for execution, `llm.py` for providers.

| Concern | Today (single node) | Multi-node |
|---|---|---|
| Job and page state | `status.json` per job, in-memory cache | PostgreSQL (jobs and pages tables, row-level updates) |
| Files (PDFs, images, text) | Local disk | Object storage (S3 / MinIO), with signed URLs for page images |
| Work distribution | asyncio tasks in-process | Queue (Redis/Celery, SQS, RabbitMQ) with stateless workers |
| Global rate limit | `asyncio.Semaphore` | Distributed limiter (Redis token bucket) |
| Live progress | In-process subscriber queues | Redis pub/sub or a message bus behind the SSE endpoints |
| Identity | Capability URL | SSO / auth, with an `owner_id` on each job |

---

## Design decisions and tuning

The configuration was chosen by comparing outputs on real notes:

| Setting | Value | Rationale |
|---|---|---|
| `OPENAI_MODEL` | `gpt-5.5` | `gpt-4.1` missed most strikethroughs. |
| `LLM_REASONING_EFFORT` | `medium` | `low` was ~4–5× faster but broke a table's column order on a dense page. |
| `LLM_IMAGE_DETAIL` | `original` | `high` downsizes the page, and small marks (a strike through a small box, "Mb" vs "Mo") disappear. `original` keeps the full render. |
| `RENDER_DPI` / `IMAGE_FORMAT` | `300` / `jpeg` | With `original`, DPI matters: 300 DPI (~10k image tokens) kept noticeably more of the writer's exact spellings than 200 DPI (~4.6k). JPEG vs PNG made no difference in testing. |
| `SPLIT_MODE` | `auto` | Always splitting reads tiny marks slightly better, but it cuts mindmaps and flowcharts in half and costs ~65% more tokens. `auto` splits only when output is cut off. |
| `USE_TEXT_LAYER_HINT` | `false` | The GoodNotes text layer leaked text hidden under stickers, and accuracy was better without it. |
| `PROOFREAD` | `false` | A second pass against zoomed tiles helped on notes with many real misspellings, but on normal notes it made more wrong changes than right ones, at ~4× the input cost. |
| Per-page calls with no history | — | Prevents mixing between pages and users, makes retries safe to repeat, and keeps the cacheable prompt prefix identical across all requests. |
| Server-Sent Events | — | Progress only flows one way, so SSE is simpler than WebSockets. It works through proxies (`X-Accel-Buffering: no`), and the browser reconnects automatically. |

---

## Output format

The rules live in [`backend/app/prompt.py`](backend/app/prompt.py):

- **Plain text only:**
  - no markdown, bullets or LaTeX;
  - colons are spaced, as in `Origin : Tubercle`;
  - printed page numbers, headers and footers are dropped.
- **Structured blocks are tagged and written out in order:**
  - `<Table>`: column by column;
  - `<Flowchart>` and `<Mindmap>`: box by box, top to bottom and left to right;
  - `<Image caption>`: only for real pictures.
- **Deletions are respected:**
  - struck-through, scribbled or X-ed out text is left out, in any ink colour;
  - a word written above a struck word replaces it in place;
  - editor notes ("Note to ID", "Replace with table") are left out.
- **Copied exactly:**
  - spelling, case, symbols (γ, ≥, ±) and abbreviations (PYQ, C/F);
  - formulas on one line: `(Km + [S])/Vmax`, `Ca2+`.
- **Safety net:** `clean_output` strips any markdown or template leftovers the model produces.

---

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/api/info` | Provider, model, concurrency limits, upload cap, `needs_key` |
| POST | `/api/jobs` | Upload a PDF (multipart field `file`); returns the job view |
| GET | `/api/jobs/{id}` | Job state with all pages and texts |
| DELETE | `/api/jobs/{id}` | Delete a job and its files |
| GET | `/api/jobs/{id}/events` | SSE stream: `snapshot`, then `page` / `job` events, with a heartbeat every 15 s |
| GET | `/api/jobs/{id}/pages/{n}/image` | Rendered page image |
| POST | `/api/jobs/{id}/pages/{n}/retry` | Re-run one page (`409` if it is in flight) |
| POST | `/api/jobs/{id}/retry-failed` | Re-run every failed page |
| PUT | `/api/jobs/{id}/pages/{n}/text` | Save a reviewer edit: `{"text": "..."}` |
| GET | `/api/jobs/{id}/download?format=pdf\|txt\|md\|json` | Comparison PDF or full transcript |

---

## Configuration

All settings are environment variables (or `.env`); see [`.env.example`](.env.example).

| Variable | Value in `.env.example` | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` (from the key prefix), `openai`, `gemini`, `claude`, `vllm`, `mock` |
| `LLM_API_KEY` | — | Provider key; server-side only |
| `OPENAI_MODEL` / `GEMINI_MODEL` / `CLAUDE_MODEL` | `gpt-5.5` / `gemini-3.8-flash` / `claude-opus-5-5` | Model per provider (`LLM_MODEL` overrides all three) |
| `LLM_REASONING_EFFORT` | `medium` | `reasoning_effort` (OpenAI), `thinkingLevel` (Gemini), `effort` (Claude) |
| `LLM_MAX_OUTPUT_TOKENS` | `16000` | Output cap, including reasoning |
| `LLM_IMAGE_DETAIL` | `original` | OpenAI image detail |
| `LLM_TIMEOUT_S` | `180` | Per-request timeout |
| `GLOBAL_CONCURRENCY` | `6` | In-flight LLM requests, server-wide |
| `PER_JOB_CONCURRENCY` | `3` | In-flight LLM requests per job |
| `MAX_ATTEMPTS` | `3` | Attempts per page for transient errors |
| `RENDER_DPI` / `IMAGE_FORMAT` / `JPEG_QUALITY` | `300` / `jpeg` / `90` | Page rendering |
| `SPLIT_MODE` | `auto` | `auto`, `always`, `never` |
| `USE_TEXT_LAYER_HINT` / `PROOFREAD` | `false` / `false` | Optional passes; see [Design decisions](#design-decisions-and-tuning) |
| `DATA_DIR` | `data/jobs` | Job storage root |
| `MAX_UPLOAD_MB` / `JOB_TTL_HOURS` | `200` / `72` | Upload cap, retention |

---

## Project layout

```
.
├── run.sh                    creates the venv on first run, starts Uvicorn (single worker)
├── .env.example              configuration template
├── backend/
│   ├── app/
│   │   ├── main.py           FastAPI app: routes, SSE, static files, TTL cleanup
│   │   ├── worker.py         pipeline: scheduling, admission control, retries, splitting
│   │   ├── store.py          job state, atomic persistence, locks, pub/sub
│   │   ├── llm.py            provider adapters and error classification
│   │   ├── preprocess.py     rendering, blank detection, page splitting
│   │   ├── prompt.py         system prompt and output cleaning
│   │   ├── export.py         side-by-side Comparison PDF
│   │   └── config.py         settings and provider detection
│   ├── tests/test_pipeline.py
│   ├── tools/run_pdf.py      CLI: runs a PDF through the same pipeline (for A/B testing settings)
│   └── requirements.txt
├── frontend/                 index.html, app.js, styles.css (no build step)
└── docs/                     project report and guides
```

---

## Testing

```bash
cd backend && ../.venv/bin/python -m pytest -q
```

The suite has 18 tests. It runs against mock providers and needs no API key. It covers:

- **Isolation:** concurrent jobs stay isolated.
- **Pipeline guarantees:**
  - every page completes despite rate limits;
  - cut-off output is retried as two halves;
  - a permanent error fails only its own page;
  - running out of credit is not retried.
- **HTTP API:** end to end, including retrying failed pages.
- **Providers:**
  - Gemini and Claude response and error mapping;
  - provider detection from the key.
- **Output:**
  - text cleaning and formula formatting;
  - the proofread logic;
  - Comparison PDF layout.
- **Secrets:** the API key cannot be read or changed over HTTP.

---

## Known limitations

- **No authentication.** Job access is by an unguessable link, so anyone with a job's URL can view, edit or
  delete that job. This suits a trusted private network; add SSO and job ownership before exposing it more
  widely.
- **Single process.** Horizontal scaling needs the changes listed in [Scaling path](#scaling-path).
- **Throughput depends on the provider.** Overall speed is set by the LLM account's rate-limit tier and by
  how long each page's reasoning takes.
- **Model limits.** Very small marks, such as a single slash through a short word, can still be missed. The
  model may occasionally "correct" a misspelled term towards the standard medical spelling.
