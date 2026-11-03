# Notes Transcriber

Converts handwritten GoodNotes PDFs into InDesign-ready plain text. Each page is sent to the LLM on its own and shown next to the original page.

## Run

```bash
cp .env.example .env     # then paste an OpenAI, Gemini or Claude key into LLM_API_KEY
./run.sh                 # http://localhost:8080
```

`run.sh` creates `.venv` and installs `backend/requirements.txt` on first run (Python 3.9+).
Set `LLM_PROVIDER=mock` to try the app without an API key. The mock provider echoes the GoodNotes text layer instead of calling a model.

### Switching between OpenAI, Gemini and Claude

With `LLM_PROVIDER=auto` (the default), the provider is picked from the key in `LLM_API_KEY`, and the model from that provider's own line. To switch, paste a different key and restart.

| Key starts with | Provider | Model setting | Default |
|---|---|---|---|
| `sk-` | OpenAI | `OPENAI_MODEL` | `gpt-5.5` |
| `AIza` or `AQ.` | Gemini (AI Studio) | `GEMINI_MODEL` | `gemini-3.8-flash` |
| `sk-ant-` | Claude | `CLAUDE_MODEL` | `claude-opus-5-5` |

- `LLM_REASONING_EFFORT` (low / medium / high) is sent as `reasoning_effort` to OpenAI, `thinkingLevel` to Gemini and `output_config.effort` to Claude.
- `LLM_TEMPERATURE` is ignored for Claude, whose current models reject it. Leave it empty for Gemini 3 and gpt-5.x.
- Each provider's errors map onto the same retry rules. Rate limits and overload are retried, waiting as long as the API asks (up to 60 s). Bad keys, unknown models and empty balances fail at once. A Gemini free-tier key gets no quota at all for Pro models, so those pages fail with a message saying so.
- Claude Opus 5.5 requests opt into Anthropic's server-side refusal fallback (`fallbacks: "default"`).

Using vLLM instead of OpenAI:

```
LLM_PROVIDER=vllm
LLM_BASE_URL=http://<gpu-host>:8000/v1
LLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
```

## How it works

```
Browser ──upload──▶ FastAPI POST /api/jobs ──▶ job_id (UUID), data/jobs/{job_id}/
                         │
                         ▼
                 Page preprocessor (PyMuPDF, 200 DPI JPEG, text-layer hint, blank detection)
                         │  one task per page
                         ▼
                 Per-job gate (PER_JOB_CONCURRENCY) ─▶ Global gate (GLOBAL_CONCURRENCY)
                         │
                         ▼
                 LLM call: system prompt + ONE page image, no history
                         │
                 validate ─┬─ ok ──────────────▶ save results/pNNN.txt, push SSE event
                           ├─ 429/5xx/empty ───▶ back off, retry (MAX_ATTEMPTS)
                           ├─ cut off (length) ▶ split page at the emptiest row, retry as 2 halves
                           └─ gave up ─────────▶ page "failed", Retry button in UI
```

**User isolation.** Every upload is its own job with its own folder, and the browser only talks to `/api/jobs/{its job_id}`. LLM requests are stateless, there are no module-level result variables and no shared caches.

**Completeness.** A page always ends as `done`, `blank` or `failed`. The job reports `completed` only when every page has ended, and downloads are built from all page files in page order.

**Server restarts.** Unfinished jobs resume on startup, and jobs are deleted after `JOB_TTL_HOURS`.

Run a single uvicorn worker (as `run.sh` does). The queue and semaphores live in that process. To scale beyond one process, swap the in-process queue for Redis (arq/RQ).

## Output format

The format is defined in [backend/app/prompt.py](backend/app/prompt.py). It keeps the rules of the previous transcriber: plain text, `<Table>` column by column, `<Image caption>`, `<Flowchart>`, ` : ` colon spacing, and no bullets, markdown or LaTeX. These defaults were added:

- Editorial and ID notes are **omitted, not applied**. This includes "Note to ID", "Put this 1st in table", "Change to …", "Add here" and "Screenshot from … pg …".
- A large X drawn over a table column, box or image deletes that whole region.
- Green highlighter behind content counts as content. Only green-ink notes are dropped.
- Video timestamps (`00:16:12`) are kept. Source page references (`pg : 28`) are dropped.
- Recommended OpenAI setup: `OPENAI_MODEL=gpt-5.5`, `LLM_REASONING_EFFORT=medium`, empty `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS=16000`. `gpt-4.1` missed most strikethroughs in testing.
- Pasted textbook screenshots are transcribed like handwriting.
- Side-by-side blocks are read left block first, then right.
- A `clean_output` safety net strips code fences, `#` headings, `**` and leading bullet characters. It never rewrites content.
- `<Mindmap>`: each coloured box is one block, written line by line, with one blank line between boxes, top-to-bottom and left-to-right.

### Reviewer fixes (2026-11-01, from comments on the Carbohydrates Part 2 export)

| Comment | Change in the prompt |
|---|---|
| Crossed-out content was transcribed (pages 2, 3, 8), including crossed-out list numbers | Strike rules now cover single words, step chains, table cells, struck list numbers and looping scribbles, with a re-check before each line |
| Spelling changed, "PYQ" read as "PUB Subs", "C/F" written as "CF", brackets dropped | New rule: copy exactly, no spelling corrections, keep slashes and brackets, known abbreviations listed |
| Extra semicolon changed the structure | No punctuation that is not on the page |
| A continuation line was tagged `<Image caption>` | `<Image caption>` only for pictures and their labels |
| Table cell items joined with semicolons | Items inside a cell are now written one per line |
| Font size changes on long pages of the side-by-side PDF | Left as is: the export shrinks long text so each page stays on one sheet |

## API

| Method | Path | |
|---|---|---|
| POST | `/api/jobs` | upload PDF (multipart `file`) |
| GET | `/api/jobs/{id}` | job + all pages |
| GET | `/api/jobs/{id}/events` | server-sent events (snapshot, then page/job updates) |
| GET | `/api/jobs/{id}/pages/{n}/image` | rendered page |
| POST | `/api/jobs/{id}/pages/{n}/retry` | re-run one page |
| PUT | `/api/jobs/{id}/pages/{n}/text` | save a manual edit `{"text": "..."}` |
| GET | `/api/jobs/{id}/download?format=txt\|md\|json` | full transcript |

## Tests

```bash
cd backend && ../.venv/bin/python -m pytest -q
```

The tests use a scripted provider with no network access. They cover:

- two concurrent jobs never mixing content;
- rate limits and empty responses being retried until every page completes;
- cut-off output being retried as two halves;
- a permanent error failing only its own page;
- output clean-up;
- the HTTP API end to end.
