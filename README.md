# Notes Transcriber

This tool turns handwritten GoodNotes PDFs into plain text that can go straight into InDesign.
You upload a PDF, every page is sent to a vision LLM on its own, and the transcript shows up page by
page right next to the original page, so you can check it, fix it and download it.

It works with OpenAI, Gemini or Claude. You only change the API key in `.env`, nothing in the code.

---

## Running it

```bash
cp .env.example .env     # paste an OpenAI, Gemini or Claude key into LLM_API_KEY
./run.sh                 # opens on http://localhost:8080
```

The first run creates `.venv` and installs `backend/requirements.txt` (Python 3.9+).
If you just want to click around without a key, set `LLM_PROVIDER=mock`.

### Mac app for other people

```bash
./build_mac_app.sh       # about 20 minutes; output: build/out/Notes Transcriber.app
```

The app is compiled with Nuitka, so it holds no `.py` source, no `.env` and no API key. When it is opened, it
starts the transcriber on that Mac only (`127.0.0.1:8765`) and opens it in the browser. The first time, it asks for
the user's own API key, checks it with a free API call, and saves it in
`~/Library/Application Support/Notes Transcriber/` (jobs and `app.log` are kept there too). The app has no window:
use **Quit app** in the page to stop it. It uses the same settings as `.env` (gpt-5.5, medium, 300 DPI, `original`).
The system prompt is not secret: it is sent with every request and can show up in the user's OpenAI logs.

To share it, send `build/out/Notes Transcriber.zip` (zip it with
`ditto -c -k --keepParent "build/out/Notes Transcriber.app" "build/out/Notes Transcriber.zip"`). It runs on Apple
Silicon Macs (M1 or later) with macOS 11+. The app is not signed with an Apple developer ID, so the first open is
blocked: right-click the app and choose **Open**, or allow it under System Settings → Privacy & Security.

---

## How it works, from upload to download

This is the full path a PDF takes through the app.

```mermaid
flowchart TD
    A(["User drops a PDF in the browser"]) --> B["POST /api/jobs"]
    B --> C{"Is it a PDF<br/>under MAX_UPLOAD_MB?"}
    C -- no --> C1["Error shown in the UI<br/>job folder deleted"]
    C -- yes --> D["New job: random job id<br/>folder data/jobs/job_id/<br/>PDF saved as source.pdf"]
    D --> E["PyMuPDF reads the page sizes<br/>status.json gets one entry per page"]
    E --> F["Browser opens the live event stream<br/>GET /api/jobs/id/events"]
    E --> G["Pipeline starts the job"]

    subgraph PREP ["Preparation, one page at a time"]
        G --> H["Render page to an image<br/>200 DPI, JPEG 90"]
        H --> I{"Blank page?"}
        I -- yes --> I1["Page marked blank<br/>no LLM call"]
        I -- no --> J["Image saved to pages/<br/>page queued"]
    end

    J --> K["Wait for a slot<br/>per-job limit, then global limit"]

    subgraph LLM ["One LLM call per page"]
        K --> L["System prompt + this page's image<br/>no chat history"]
        L --> M["OpenAI / Gemini / Claude"]
        M --> N{"What came back?"}
    end

    N -- "text" --> O["clean_output: strip markdown,<br/>bullets, page footers"]
    O --> P["Saved to results/pNNN.txt<br/>page done"]
    N -- "cut off at the token limit" --> Q["Split the page at its emptiest row<br/>retry as top + bottom halves"]
    Q --> K
    N -- "rate limit, overload,<br/>empty answer" --> R["Wait with backoff<br/>or as long as the API asks"]
    R --> S{"Attempts left?"}
    S -- yes --> K
    S -- no --> T["Page failed<br/>error shown on the page"]
    N -- "bad key, no quota,<br/>unknown model" --> T

    P --> U["Event pushed to the browser"]
    I1 --> U
    T --> U
    U --> V["UI updates that page:<br/>image left, text right,<br/>coloured Table / Image / Flowchart / Mindmap tags"]
    V --> W{"Reviewer happy?"}
    W -- "edit text" --> X["PUT .../text<br/>saved as pNNN.edited.txt"]
    W -- "retry page" --> K
    X --> V
    W -- yes --> Y{"All pages finished?"}
    Y -- yes --> Z["Download menu unlocks"]
    Z --> Z1["Comparison PDF<br/>original page next to its text"]
    Z --> Z2["Plain text / Markdown / JSON<br/>all pages in order"]
```

A few important considerations:

- **Every page ends up done, blank or failed.** A job only says "completed" once every page has reached
  one of those, so a transcript can never quietly stop halfway.
- **Users never see each other's work.** Every upload gets its own job id and folder, each LLM call
  carries only one page, and there is no shared state between jobs.
- **One big PDF can't block everyone else.** Each job can only use `PER_JOB_CONCURRENCY` slots out of the
  `GLOBAL_CONCURRENCY` total, so pages from different uploads take turns.
- **Restarts are safe.** Unfinished jobs carry on when the server starts again, and old jobs are deleted
  after `JOB_TTL_HOURS`.

---

## Backend architecture

```mermaid
flowchart LR
    subgraph BROWSER ["Browser - frontend/"]
        UI["index.html + app.js<br/>upload, page viewer,<br/>editor, download menu"]
    end

    subgraph API ["FastAPI app - main.py"]
        R1["REST routes<br/>jobs, pages, retry,<br/>edit, download"]
        R2["Server-sent events<br/>live page updates"]
        R3["Static files + no-cache<br/>middleware"]
        R4["Cleanup loop<br/>deletes expired jobs"]
    end

    subgraph PIPE ["Pipeline - worker.py"]
        P1["Prepare task<br/>renders pages in order"]
        P2["Page tasks<br/>one asyncio task per page"]
        P3["Semaphores<br/>per job + global"]
        P4["Retry logic<br/>backoff, split on cut-off"]
    end

    subgraph PRE ["Preprocess - preprocess.py"]
        X1["PyMuPDF render<br/>Pillow encode<br/>blank detection<br/>page splitting"]
    end

    subgraph PROMPT ["Prompt - prompt.py"]
        Y1["System prompt<br/>formatting + deletion rules"]
        Y2["clean_output<br/>safety net"]
    end

    subgraph PROV ["Providers - llm.py"]
        L0["make_provider<br/>picks one from the key"]
        L1["OpenAI / vLLM"]
        L2["Gemini REST"]
        L3["Claude SDK"]
        L4["Mock, for testing"]
    end

    subgraph STORE ["JobStore - store.py"]
        S1["status.json per job<br/>atomic writes"]
        S2["Subscribers<br/>event queues"]
    end

    subgraph DISK ["data/jobs/job_id/"]
        D1["source.pdf<br/>pages/ hints/ results/"]
    end

    EXP["export.py<br/>Comparison PDF"]

    UI -- "HTTP" --> R1
    R2 -- "SSE" --> UI
    R3 --> UI
    R1 --> PIPE
    R1 --> STORE
    R1 --> EXP
    P1 --> X1
    P2 --> P3 --> L0
    L0 --> L1 & L2 & L3 & L4
    P2 --> Y1
    P2 --> Y2
    PIPE --> STORE
    STORE --> D1
    S2 --> R2
    R4 --> STORE
    EXP --> D1
```

What each part does:

| File | Job |
|---|---|
| `backend/app/main.py` | The FastAPI app: routes, the event stream, serving the frontend, and the cleanup loop. |
| `backend/app/worker.py` | The `Pipeline`. It renders pages, schedules one task per page, enforces the concurrency limits, and decides when to retry, split or give up. |
| `backend/app/preprocess.py` | PDF to image (PyMuPDF), JPEG/PNG encoding, blank-page check, and cutting a page into two halves. |
| `backend/app/llm.py` | One class per provider behind the same `transcribe(image, text)` call. Each one maps its own errors to "retry" or "give up". |
| `backend/app/prompt.py` | The system prompt with all the formatting and deletion rules, plus `clean_output`. |
| `backend/app/store.py` | Jobs on disk: `status.json`, page results, manual edits, and the queues that feed the event stream. |
| `backend/app/export.py` | Builds the Comparison PDF. Long text flows into two columns or continues on extra sheets, instead of shrinking the font. |
| `backend/app/config.py` | Reads `.env` and works out the provider from the key. |
| `backend/tools/run_pdf.py` | Runs a PDF from the command line, which is used for comparing settings. |
| `frontend/` | Plain HTML, CSS and JavaScript. No build step. |

Each job lives in its own folder:

```
data/jobs/<job_id>/
├── source.pdf          the uploaded file
├── status.json         job + page states, token usage
├── pages/p001.jpg      what the LLM sees
├── hints/p001.txt      GoodNotes text layer (only used if the hint is on)
└── results/p001.txt    the transcript (p001.edited.txt after a manual edit)
```

The queue and semaphores live in one process, so a single uvicorn worker is used (as configured by `run.sh`
does). To scale past one process, the in-process queue would have to move to something like Redis.

---

## Switching between OpenAI, Gemini and Claude

With `LLM_PROVIDER=auto` (the default), the provider comes from the key and the model from that
provider's line in `.env`. To switch, paste a different key and restart.

| Key starts with | Provider | Model setting | Default |
|---|---|---|---|
| `sk-` | OpenAI | `OPENAI_MODEL` | `gpt-5.5` |
| `AIza` or `AQ.` | Gemini (AI Studio) | `GEMINI_MODEL` | `gemini-3.8-flash` |
| `sk-ant-` | Claude | `CLAUDE_MODEL` | `claude-opus-5-5` |

- `LLM_REASONING_EFFORT` (low / medium / high) is sent as `reasoning_effort` to OpenAI, `thinkingLevel`
  to Gemini and `effort` to Claude.
- Rate limits and overload are retried, waiting as long as the API asks (up to 60 s). A bad key, an
  unknown model or an empty balance fails straight away with a clear message.
- A free-tier Gemini key has no quota for the Pro models, so stick to Flash there.
- For a self-hosted model, use `LLM_PROVIDER=vllm` with `LLM_BASE_URL` and `LLM_MODEL`.

---

## Output format

The rules live in [backend/app/prompt.py](backend/app/prompt.py). In short:

- Plain text only: no markdown, bullets or LaTeX. Colons get a space on both sides (`Origin : Tubercle`).
- `<Table>` is written column by column, one cell item per line, with a blank line between columns.
- `<Image caption>` is only for real pictures and their labels.
- `<Flowchart>` and `<Mindmap>` are written box by box, top to bottom and left to right.
- Anything struck through, scribbled over or X-ed out is left out, whatever the pen colour. A word
  written above a struck word replaces it in that same spot.
- Notes for the editor ("Replace with table on next page", "Note to ID") are left out. The block they
  refer to is only left out when it is removed (crossed out, covered, or the note says replace/delete).
  A block that is just outlined for a "move this" or "combine" note is still transcribed.
- Formulas are copied as written, on one line: `1/vi`, `(Km + [S])/Vmax`, `Ca2+`. Subscripts and
  superscripts are written as normal characters after their base (`2³` becomes `23`), never LaTeX, `_`/`^` or
  "Numerator : / Denominator :".
- Text is copied exactly: spelling, letter case, brackets, symbols (γ, ≥, ±) and abbreviations like
  PYQ, C/F and C/I.
- Printed page numbers, running headers and footers are dropped. Video timestamps are kept.

---

## Selected settings, and why

Several combinations were tested on real notes. These are the settings that worked best:

| Setting | Value | Why |
|---|---|---|
| `OPENAI_MODEL` | `gpt-5.5` | `gpt-4.1` missed most strikethroughs. |
| `LLM_REASONING_EFFORT` | `medium` | `low` is faster but broke a table's column order on a dense page. |
| `USE_TEXT_LAYER_HINT` | `false` | The GoodNotes text layer leaked text hidden under stickers, and turning it off actually scored better. |
| `RENDER_DPI` / `IMAGE_FORMAT` | `300` / `jpeg` | With `high` detail, 200 vs 300 DPI and JPEG vs PNG made no difference, because OpenAI scales every page to the same size. With `original` the DPI does count: 300 DPI costs about 10k image tokens per page instead of 4.6k, and kept noticeably more of the writer's misspellings. |
| `PROOFREAD` / `PROOFREAD_DPI` | `false` / `400` | A second pass that compares the text with zoomed tiles of the page and changes words back to the ink. It helped on a PDF full of real misspellings (18 of 25 kept instead of 5–10), but on normal PDFs it invented misspellings (14 wrong changes vs 11 right across three PDFs) and cost about 4× the input tokens on A4 pages, so it is off. |
| `LLM_IMAGE_DETAIL` | `original` | With `high`, OpenAI shrinks the page to 768 px wide and small marks (a strike through a small box, "Mb" vs "Mo", a capital E) disappear. `original` sends the full 200 DPI page for about 25% more input tokens. |
| `SPLIT_MODE` | `auto` | Always splitting reads tiny marks better, but it cuts mindmaps and flowcharts in half and costs about 65% more tokens. `auto` only splits when the answer gets cut off. |

The main thing still hard for the model is very small marks, like a single slash through "at" or the bar
under ≥. With `high` detail these are only a pixel or two wide, which is why I switched to `original`.
The model can also still "correct" a word towards the medical term it knows (e.g. adding a γ).

---

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/info` | Provider and model in use |
| POST | `/api/jobs` | Upload a PDF (multipart field `file`) |
| GET | `/api/jobs/{id}` | Job with all its pages |
| DELETE | `/api/jobs/{id}` | Delete a job |
| GET | `/api/jobs/{id}/events` | Live updates (server-sent events) |
| GET | `/api/jobs/{id}/pages/{n}/image` | The rendered page |
| POST | `/api/jobs/{id}/pages/{n}/retry` | Re-run one page |
| POST | `/api/jobs/{id}/retry-failed` | Re-run every failed page |
| PUT | `/api/jobs/{id}/pages/{n}/text` | Save a manual edit `{"text": "..."}` |
| GET | `/api/jobs/{id}/download?format=pdf\|txt\|md\|json` | Comparison PDF or the full transcript |

---

## Tests

```bash
cd backend && ../.venv/bin/python -m pytest -q
```
