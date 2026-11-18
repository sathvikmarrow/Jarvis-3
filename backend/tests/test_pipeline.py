"""Pipeline tests with a scripted provider (no network).

Covers the two bugs of the old app:
  * isolation  - concurrent jobs never see each other's content
  * completion - every page reaches a final state, even with rate limits and cut-off output
"""
from __future__ import annotations

import asyncio
import dataclasses
import random
import time
from pathlib import Path
from typing import Callable, List, Optional

import fitz
from fastapi.testclient import TestClient

from app.config import load_settings
from app.llm import LLMProvider, LLMResult, PermanentLLMError, TransientLLMError
from app.main import create_app
from app.store import JobStore
from app.worker import Pipeline


def make_pdf(path: Path, page_texts: List[Optional[str]]) -> Path:
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page(width=595, height=842)
        if text:
            for i, line in enumerate(text.split("\n")):
                page.insert_text((60, 80 + i * 40), line, fontsize=18)
    doc.save(path)
    return path


def hint_of(user_text: str) -> str:
    if "<recognition_hint>" not in user_text:
        return ""
    return user_text.split("<recognition_hint>\n", 1)[1].split("\n</recognition_hint>", 1)[0]


class ScriptedProvider(LLMProvider):
    """Echoes the page's text-layer hint. `behaviour(call_no, user_text)` may raise or return a result."""

    name = "scripted"
    model = "scripted"

    def __init__(self, behaviour: Optional[Callable[[int, str], Optional[LLMResult]]] = None):
        self.behaviour = behaviour
        self.calls: List[str] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        self.calls.append(user_text)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(random.uniform(0.005, 0.03))
            if self.behaviour:
                result = self.behaviour(len(self.calls), user_text)
                if result is not None:
                    return result
            return LLMResult(text=hint_of(user_text), finish_reason="stop", prompt_tokens=10, completion_tokens=5)
        finally:
            self.in_flight -= 1


def make_settings(tmp_path: Path, **overrides):
    base = load_settings()
    values = dict(
        llm_provider="mock", data_dir=tmp_path / "jobs", global_concurrency=3, per_job_concurrency=2,
        max_attempts=3, render_dpi=72, split_mode="auto", use_text_layer_hint=True,
    )
    values.update(overrides)
    return dataclasses.replace(base, **values)


async def submit(store: JobStore, pipeline: Pipeline, pdf: Path):
    from app.preprocess import page_dimensions

    job = store.create_job(pdf.name, "scripted")
    job.pdf_path.write_bytes(pdf.read_bytes())
    async with job.lock:
        store.init_pages(job, page_dimensions(job.pdf_path))
    pipeline.start_job(job)
    return job


def run_jobs(tmp_path: Path, provider: ScriptedProvider, pdfs: List[Path], **settings_overrides):
    settings = make_settings(tmp_path, **settings_overrides)

    async def main():
        store = JobStore(settings.data_dir)
        pipeline = Pipeline(store, provider, settings, backoff_base=0.01)
        pipeline.start()
        jobs = [await submit(store, pipeline, pdf) for pdf in pdfs]
        await asyncio.wait_for(asyncio.gather(*(pipeline.wait_for_job(j) for j in jobs)), timeout=60)
        return store, jobs

    return asyncio.run(main())


def test_concurrent_jobs_are_isolated(tmp_path):
    words_a = [f"ALPHA page {i}" for i in range(1, 7)]
    words_b = [f"BRAVO page {i}" for i in range(1, 9)]
    pdf_a = make_pdf(tmp_path / "a.pdf", words_a)
    pdf_b = make_pdf(tmp_path / "b.pdf", words_b)
    provider = ScriptedProvider()

    store, (job_a, job_b) = run_jobs(tmp_path, provider, [pdf_a, pdf_b])

    for job, own, other, expected in ((job_a, "ALPHA", "BRAVO", words_a), (job_b, "BRAVO", "ALPHA", words_b)):
        assert job.state["status"] == "completed"
        for num, word in enumerate(expected, start=1):
            text = job.read_text(num)
            assert word in text, f"page {num} of {own} job lost its own text"
            assert other not in text, f"{other} content leaked into {own} job"
    # every single request carried content from exactly one job
    for call in provider.calls:
        assert ("ALPHA" in call) != ("BRAVO" in call)
    # concurrency gate respected
    assert provider.max_in_flight <= 3


def test_every_page_completes_despite_rate_limits(tmp_path):
    pdf = make_pdf(tmp_path / "six.pdf", [f"Line for page {i}" for i in range(1, 7)])

    def flaky(call_no, user_text):
        if "page 3" in user_text and flaky.page3_failures < 2:
            flaky.page3_failures += 1
            raise TransientLLMError("429 rate limited")
        if "page 5" in user_text and flaky.page5_empty < 1:
            flaky.page5_empty += 1
            return LLMResult(text="", finish_reason="stop")
        return None

    flaky.page3_failures = 0
    flaky.page5_empty = 0
    store, (job,) = run_jobs(tmp_path, ScriptedProvider(flaky), [pdf])

    assert job.state["status"] == "completed"
    assert [p["status"] for p in job.state["pages"]] == ["done"] * 6
    assert job.page(3)["attempts"] == 3
    transcript = store.assemble_transcript(job)
    for i in range(1, 7):
        assert f"--- PAGE {i} ---" in transcript
        assert f"Line for page {i}" in transcript


def test_cut_off_output_is_retried_in_two_halves(tmp_path):
    pdf = make_pdf(tmp_path / "long.pdf", ["Dense page text"])

    def truncating(call_no, user_text):
        if "one complete page" in user_text:
            return LLMResult(text="Dense page te", finish_reason="length")
        if "TOP PART" in user_text:
            return LLMResult(text="top half text", finish_reason="stop")
        if "BOTTOM PART" in user_text:
            return LLMResult(text="bottom half text", finish_reason="stop")
        return None

    store, (job,) = run_jobs(tmp_path, ScriptedProvider(truncating), [pdf])

    page = job.page(1)
    assert page["status"] == "done"
    assert page["segments"] == 2
    assert job.read_text(1) == "top half text\n\nbottom half text"


def test_permanent_error_fails_only_that_page(tmp_path):
    pdf = make_pdf(tmp_path / "three.pdf", ["first", "second", "third"])

    def bad_page_two(call_no, user_text):
        if "second" in user_text:
            raise PermanentLLMError("invalid image")
        return None

    store, (job,) = run_jobs(tmp_path, ScriptedProvider(bad_page_two), [pdf])

    assert [p["status"] for p in job.state["pages"]] == ["done", "failed", "done"]
    assert job.state["status"] == "completed_with_errors"
    assert "invalid image" in job.page(2)["error"]


def test_output_cleanup_strips_markdown_but_keeps_content(tmp_path):
    pdf = make_pdf(tmp_path / "md.pdf", ["x"])
    md = "```\n# Heading\n**Bold** : value\n- bullet item\n• dot item\n1) numbered label\n00:16:12\n```"

    store, (job,) = run_jobs(
        tmp_path, ScriptedProvider(lambda n, t: LLMResult(text=md, finish_reason="stop")), [pdf]
    )

    assert job.read_text(1) == "Heading\nBold : value\nbullet item\ndot item\n1) numbered label\n00:16:12"


def test_printed_template_lines_are_removed():
    from app.prompt import clean_output

    raw = (
        "----- Active space -----\n\n<Mindmap>\nManagement of endometriosis\n\n"
        "Gynaecology Revision • v4.2 • Marrow 8.0 • 2025\nMedicine • v1.0 • Marrow 8.0 • 2025"
    )
    assert clean_output(raw) == "<Mindmap>\nManagement of endometriosis"


def test_formulas_come_out_as_plain_copyable_text():
    from app.prompt import clean_output

    assert clean_output(r"$\frac{1}{v_i} = \frac{K_m}{V_{max}} \cdot \frac{1}{[S]}$") == "1/vi = Km/Vmax · 1/[S]"
    assert clean_output(r"\frac{K_m + [S]}{V_{max}}") == "(Km + [S])/Vmax"
    assert clean_output("Ca^{2+} , 10^{-3} , K_{d}") == "Ca2+ , 10-3 , Kd"
    assert clean_output("2³ , Ca²⁺ , H₂O , 1/vᵢ , e⁻") == "23 , Ca2+ , H2O , 1/vi , e-"
    assert clean_output("≥ 34 weeks , 37 °C , β-hCG , ⊕") == "≥ 34 weeks , 37 °C , β-hCG , ⊕"
    assert clean_output("Numerator : 1\nDenominator : vi") == "1/vi"
    assert clean_output("Fill in ____ , cost $5") == "Fill in ____ , cost $5"


def test_proofread_fixes_are_applied_only_when_certain():
    from app.prompt import apply_spelling_fixes

    text = "Drugs : Ceftolozane\nUse : Empirical DOC\nEmpirical therapy"
    fixes = [
        {"line": "Drugs : Ceftolozane", "transcribed": "Ceftolozane", "ink": "Ceftoloxane", "confidence": "certain"},
        {"line": "Use : Empirical DOC", "transcribed": "Empirical", "ink": "Emperical", "confidence": "certain"},
        {"line": "Empirical therapy", "transcribed": "therapy", "ink": "theraphy", "confidence": "unsure"},
        {"line": "nowhere", "transcribed": "absent", "ink": "x", "confidence": "certain"},
        "not a dict",
    ]
    fixed, applied = apply_spelling_fixes(text, fixes)
    # only the named line changes; the unsure fix and the unmatched word are ignored
    assert fixed == "Drugs : Ceftoloxane\nUse : Emperical DOC\nEmpirical therapy"
    assert applied == ["Ceftolozane -> Ceftoloxane", "Empirical -> Emperical"]


def test_proofread_pass_runs_after_transcription_and_never_fails_the_page(tmp_path):
    class Proofreading(ScriptedProvider):
        def __init__(self, reply):
            super().__init__()
            self.reply, self.tile_counts = reply, []

        async def proofread(self, images, user_text):
            self.tile_counts.append(len(images))
            if isinstance(self.reply, Exception):
                raise self.reply
            word = user_text.split("<transcription>\n", 1)[1].split()[0]
            return LLMResult(text=self.reply.replace("WORD", word), finish_reason="stop", prompt_tokens=7, completion_tokens=3)

    pdf = make_pdf(tmp_path / "p.pdf", ["Anaerobes page"])
    good = Proofreading('{"fixes": [{"line": "", "transcribed": "WORD", "ink": "Anerobes", "confidence": "certain"}]}')
    _, (job,) = run_jobs(tmp_path / "ok", good, [pdf], proofread=True, proofread_dpi=72)
    assert good.tile_counts == [4]
    assert job.read_text(1).startswith("Anerobes page")
    assert job.state["pages"][0]["usage"]["prompt_tokens"] == 17  # transcription + proofread

    broken = Proofreading(RuntimeError("proofread down"))
    _, (job,) = run_jobs(tmp_path / "err", broken, [pdf], proofread=True, proofread_dpi=72)
    assert job.state["status"] == "completed"
    assert job.read_text(1).startswith("Anaerobes page")


def test_misread_pyq_tag_is_restored_but_real_terms_are_kept():
    from app.prompt import clean_output

    assert clean_output("Cofactors : P/Q\nTypes of enzymes : PYO") == "Cofactors : PYQ\nTypes of enzymes : PYQ"
    assert clean_output("Ratio : P/O") == "Ratio : P/O"
    assert clean_output("P/Q interval in text") == "P/Q interval in text"


def test_http_api_end_to_end(tmp_path):
    settings = make_settings(tmp_path)
    pdf = make_pdf(tmp_path / "api.pdf", ["Origin : Tubercle", None, "Insertion : Arytenoid"])
    app = create_app(settings, provider=ScriptedProvider())

    with TestClient(app) as client:
        assert client.post("/api/jobs", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
        assert client.post("/api/jobs", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}).status_code == 400

        res = client.post("/api/jobs", files={"file": ("api.pdf", pdf.read_bytes(), "application/pdf")})
        assert res.status_code == 200, res.text
        job_id = res.json()["job_id"]
        assert res.json()["page_count"] == 3

        deadline = time.time() + 30
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}").json()
            if state["status"] in ("completed", "completed_with_errors"):
                break
            time.sleep(0.05)
        assert state["status"] == "completed"
        assert [p["status"] for p in state["pages"]] == ["done", "blank", "done"]

        assert client.get(f"/api/jobs/{job_id}/pages/1/image").headers["content-type"] == "image/jpeg"

        edit = client.put(f"/api/jobs/{job_id}/pages/3/text", json={"text": "Insertion : Arytenoid cartilage"})
        assert edit.json()["edited"] is True

        txt = client.get(f"/api/jobs/{job_id}/download?format=txt").text
        assert "--- PAGE 1 ---\n\nOrigin : Tubercle" in txt
        assert "Insertion : Arytenoid cartilage" in txt
        data = client.get(f"/api/jobs/{job_id}/download?format=json").json()
        assert len(data["pages"]) == 3 and data["response"].startswith("--- PAGE 1 ---")

        pdf = client.get(f"/api/jobs/{job_id}/download?format=pdf")
        assert pdf.headers["content-type"] == "application/pdf"
        with fitz.open(stream=pdf.content, filetype="pdf") as exported:
            assert exported.page_count == 3
            assert exported[0].get_images()  # original page on the left
            assert "Origin : Tubercle" in exported[0].get_text()  # edited text on the right

        assert client.get("/api/jobs/" + "0" * 32).status_code == 404
        assert client.get("/api/jobs/../../etc").status_code == 404


def test_out_of_credit_is_not_retried():
    import httpx
    import openai

    from app.llm import _is_out_of_credit

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    out_of_credit = openai.RateLimitError(
        "no credits", response=response,
        body={"message": "You have no credits remaining.", "type": "insufficient_quota", "code": "credit_balance_exhausted"},
    )
    rate_limited = openai.RateLimitError(
        "slow down", response=response, body={"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"},
    )
    assert _is_out_of_credit(out_of_credit)
    assert not _is_out_of_credit(rate_limited)


def test_retry_failed_pages_endpoint(tmp_path):
    settings = make_settings(tmp_path)
    pdf = make_pdf(tmp_path / "r.pdf", ["alpha page", "beta page", "gamma page"])

    def no_credit_once(call_no, user_text):
        if "beta" in user_text and not no_credit_once.done:
            no_credit_once.done = True
            raise PermanentLLMError("The OpenAI account has no credits left.")
        return None

    no_credit_once.done = False
    app = create_app(settings, provider=ScriptedProvider(no_credit_once))

    def wait(client, job_id):
        deadline = time.time() + 30
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}").json()
            if state["status"] in ("completed", "completed_with_errors"):
                return state
            time.sleep(0.05)
        raise AssertionError("job did not finish")

    with TestClient(app) as client:
        job_id = client.post("/api/jobs", files={"file": ("r.pdf", pdf.read_bytes(), "application/pdf")}).json()["job_id"]
        state = wait(client, job_id)
        assert [p["status"] for p in state["pages"]] == ["done", "failed", "done"]
        assert state["pages"][1]["attempts"] == 1  # permanent errors are not retried

        assert client.post(f"/api/jobs/{job_id}/retry-failed").json() == {"retried": [2]}
        state = wait(client, job_id)
        assert state["status"] == "completed"
        assert "beta page" in state["pages"][1]["text"]


def test_provider_is_detected_from_the_key(monkeypatch):
    from app.config import detect_provider

    assert detect_provider("sk-proj-abc") == "openai"
    assert detect_provider("sk-ant-api03-abc") == "claude"
    assert detect_provider("AIzaSyAbc") == "gemini"
    assert detect_provider("AQ.Ab8abc") == "gemini"

    for name in ("LLM_MODEL", "LLM_PROVIDER", "GEMINI_MODEL", "CLAUDE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant-api03-abc")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    settings = load_settings()
    assert (settings.llm_provider, settings.llm_model) == ("claude", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_API_KEY", "AIzaSyAbc")
    assert (load_settings().llm_provider, load_settings().llm_model) == ("gemini", "gemini-3.8-flash")


def _gemini_provider(tmp_path, handler):
    import httpx

    from app.llm import GeminiProvider

    provider = GeminiProvider(make_settings(tmp_path, llm_provider="gemini", llm_model="gemini-test", reasoning_effort="low"))
    provider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


def test_gemini_responses_and_errors_are_mapped(tmp_path):
    import json

    import httpx
    import pytest

    sent = {}

    def ok(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": "Page text"}]},
                            "finishReason": "MAX_TOKENS"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7},
        })

    result = asyncio.run(_gemini_provider(tmp_path, ok).transcribe(b"jpeg", "hint"))
    assert (result.text, result.finish_reason, result.completion_tokens) == ("Page text", "length", 12)
    assert result.reasoning_tokens == 7
    assert sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert sent["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"

    def error(status, message, details=()):
        return lambda request: httpx.Response(status, json={"error": {"code": status, "message": message, "details": list(details)}})

    def run(handler):
        return asyncio.run(_gemini_provider(tmp_path, handler).transcribe(b"jpeg", "hint"))

    with pytest.raises(TransientLLMError) as rate_limited:
        run(error(429, "Too many requests", [{"retryDelay": "17s"}]))
    assert rate_limited.value.retry_after == 17.0
    with pytest.raises(TransientLLMError):
        run(error(503, "This model is currently experiencing high demand."))
    with pytest.raises(PermanentLLMError, match="no quota"):
        run(error(429, "Quota exceeded for metric: free_tier_requests, limit: 0, model: gemini-3.1-pro"))
    with pytest.raises(PermanentLLMError):
        run(error(400, "API key not valid."))


def test_claude_responses_and_errors_are_mapped(tmp_path):
    import json

    import httpx
    import pytest

    from app.llm import ClaudeProvider

    def provider_for(handler):
        provider = ClaudeProvider(make_settings(tmp_path, llm_provider="claude", llm_model="claude-opus-5-5",
                                                llm_api_key="sk-ant-test", llm_base_url=None, reasoning_effort="low"))
        provider.client = provider.client.with_options(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return provider

    sent = {}

    def ok(request):
        sent.update(json.loads(request.content))
        sent["beta"] = request.headers.get("anthropic-beta")
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": "Page text"}],
            "stop_reason": "max_tokens", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2400, "cache_creation_input_tokens": 0},
        })

    result = asyncio.run(provider_for(ok).transcribe(b"jpeg", "hint"))
    assert (result.text, result.finish_reason, result.prompt_tokens, result.cached_tokens) == ("Page text", "length", 2410, 2400)
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["output_config"] == {"effort": "low"} and "temperature" not in sent
    assert sent["fallbacks"] == "default" and sent["beta"] == "server-side-fallback-2026-07-01"
    assert sent["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"

    def error(status, error_type, message):
        return lambda request: httpx.Response(status, json={"type": "error", "error": {"type": error_type, "message": message}})

    def run(handler):
        return asyncio.run(provider_for(handler).transcribe(b"jpeg", "hint"))

    with pytest.raises(TransientLLMError):
        run(error(529, "overloaded_error", "Overloaded"))
    with pytest.raises(TransientLLMError):
        run(error(429, "rate_limit_error", "Slow down"))
    with pytest.raises(PermanentLLMError, match="no credits"):
        run(error(400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API."))
    with pytest.raises(PermanentLLMError):
        run(error(401, "authentication_error", "invalid x-api-key"))


def test_long_text_flows_into_columns_without_shrinking():
    from app.export import build_side_by_side_pdf

    short = {"num": 1, "status": "done", "text": "Origin : Tubercle", "image": None}
    long = {"num": 2, "status": "done", "text": "\n".join(f"Line {i} of a very long page" for i in range(1, 181)), "image": None}
    with fitz.open(stream=build_side_by_side_pdf([short, long], "test"), filetype="pdf") as doc:
        assert doc.page_count == 3  # page 1 on one sheet; page 2 needs a continuation sheet
        text = "".join(p.get_text() for p in doc)
        assert all(f"Line {i} of" in text for i in (1, 90, 180))  # nothing lost
        sizes = {round(span["size"], 1) for p in doc for b in p.get_text("dict")["blocks"] for line in b.get("lines", [])
                 for span in line["spans"] if "Line" in span["text"]}
        assert len(sizes) == 1  # one font size everywhere
        assert "(continued)" in doc[2].get_text()


def test_app_starts_without_a_key_and_saves_the_one_entered(tmp_path, monkeypatch):
    """The packaged app ships with no key: it asks for one, checks it, saves it privately and uses it at once."""
    import stat

    from app import config
    from app.llm import OpenAICompatibleProvider, PermanentLLMError

    settings = make_settings(tmp_path, llm_provider="openai", llm_api_key="EMPTY")
    pdf = make_pdf(tmp_path / "k.pdf", ["Origin : Tubercle"])
    app = create_app(settings)
    fake_key = "sk-test-0000-abcd"
    accepted = {"ok": False}

    async def fake_check(self):
        if not accepted["ok"]:
            raise PermanentLLMError("The API key was refused.")

    monkeypatch.setattr(OpenAICompatibleProvider, "check_key", fake_check)

    with TestClient(app) as client:
        info = client.get("/api/info").json()
        assert info["needs_key"] is True and info["key_hint"] is None
        upload = client.post("/api/jobs", files={"file": ("k.pdf", pdf.read_bytes(), "application/pdf")})
        assert upload.status_code == 400 and "API key" in upload.json()["detail"]

        assert client.post("/api/key", json={"key": "not-a-key"}).status_code == 400
        refused = client.post("/api/key", json={"key": fake_key})
        assert refused.status_code == 400 and not config.key_file(settings.data_dir).exists()

        accepted["ok"] = True
        saved = client.post("/api/key", json={"key": f"  {fake_key}\n"})
        assert saved.status_code == 200, saved.text
        assert saved.json()["needs_key"] is False and saved.json()["key_hint"] == "abcd"
        assert fake_key not in saved.text and fake_key not in client.get("/api/info").text
        assert client.post("/api/quit").status_code == 404  # only the Mac app can stop the server

    path = config.key_file(settings.data_dir)
    assert path.read_text() == fake_key
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # next launch: no key in the environment, the saved one is used
    for name in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    reloaded = config.load_settings()
    assert reloaded.llm_api_key == fake_key and reloaded.llm_provider == "openai" and not reloaded.needs_key
