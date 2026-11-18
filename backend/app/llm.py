"""LLM providers. Every call is stateless: system prompt + one user message with one image.
No conversation history, thread id or previous_response_id is ever sent.

Each provider maps its own API onto the same contract the worker relies on:
  * finish_reason "length" when output was cut off, "content_filter" when blocked, else "stop"
  * TransientLLMError for anything worth retrying, PermanentLLMError for anything that is not
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional

import anthropic
import httpx
import openai
from openai import AsyncOpenAI

from .config import Settings
from .preprocess import image_mime
from .prompt import PROOFREAD_PROMPT, SYSTEM_PROMPT

# Same key for every page, so OpenAI routes our requests to the machines that already hold the cached
# system prompt. It changes whenever the prompt changes, so an old cache is never reused by mistake.
PROMPT_CACHE_KEY = "notes-transcriber-" + hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]


@dataclass
class LLMResult:
    text: str
    finish_reason: Optional[str]
    prompt_tokens: int = 0  # all input tokens, cached ones included
    completion_tokens: int = 0  # all output tokens, hidden reasoning included
    cached_tokens: int = 0  # input tokens served from the provider's prompt cache (billed at a discount)
    reasoning_tokens: int = 0  # hidden reasoning part of completion_tokens (0 if the provider does not report it)


class TransientLLMError(Exception):
    """Worth retrying: rate limits, timeouts, 5xx, empty responses."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after  # seconds the API asked us to wait, if it said


class PermanentLLMError(Exception):
    """Retrying will not help: bad API key, unknown model, malformed request."""


class LLMProvider:
    name = "base"
    model = ""

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        raise NotImplementedError

    async def proofread(self, images: List[bytes], user_text: str) -> Optional[LLMResult]:
        """Spelling check against zoomed page tiles; the result text is JSON. None: not supported here."""
        return None

    async def check_key(self) -> None:
        """A free call that proves the API key works. Raises PermanentLLMError if the key is refused,
        TransientLLMError if the provider could not be reached."""
        return None


class OpenAICompatibleProvider(LLMProvider):
    """Works for OpenAI and for vLLM's OpenAI-compatible server (switch base_url)."""

    def __init__(self, settings: Settings):
        self.name = settings.llm_provider
        self.model = settings.llm_model
        self.settings = settings
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.request_timeout_s,
            max_retries=0,  # retries are handled by the worker so they are visible per page
        )

    async def check_key(self) -> None:
        try:
            await self.client.models.list()
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise PermanentLLMError("The API key was refused. Check that it is copied completely and still active.") from exc
        except openai.APIError as exc:
            raise TransientLLMError(f"Could not reach the API to check the key: {exc}") from exc

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        kwargs = self._request(SYSTEM_PROMPT, user_text, [image_jpeg])
        if self.name == "openai":
            kwargs["prompt_cache_key"] = PROMPT_CACHE_KEY
        return await self._create(kwargs)

    async def proofread(self, images: List[bytes], user_text: str) -> Optional[LLMResult]:
        kwargs = self._request(PROOFREAD_PROMPT, user_text, images)
        if self.name == "openai":
            kwargs["response_format"] = {"type": "json_object"}
        return await self._create(kwargs)

    def _request(self, system: str, user_text: str, images: List[bytes]) -> dict:
        content = [{"type": "text", "text": user_text}]
        for image in images:
            data_url = f"data:{image_mime(image)};base64," + base64.b64encode(image).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": data_url, "detail": self.settings.image_detail}})
        kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if self.settings.temperature is not None:
            kwargs["temperature"] = self.settings.temperature
        if self.settings.reasoning_effort:
            kwargs["reasoning_effort"] = self.settings.reasoning_effort
        # OpenAI's newer models only accept max_completion_tokens; vLLM accepts max_tokens everywhere.
        token_param = "max_completion_tokens" if self.name == "openai" else "max_tokens"
        kwargs[token_param] = self.settings.max_output_tokens
        return kwargs

    async def _create(self, kwargs: dict) -> LLMResult:
        try:
            response = await self.client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            if _is_out_of_credit(exc):
                raise PermanentLLMError(
                    "The OpenAI account has no credits left. Add credits, then use Retry failed pages."
                ) from exc
            raise TransientLLMError(f"RateLimitError: {exc}", retry_after=_retry_after_header(exc.response)) from exc
        except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
            raise TransientLLMError(f"{type(exc).__name__}: {exc}") from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError, openai.BadRequestError) as exc:
            raise PermanentLLMError(f"{type(exc).__name__}: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500 or exc.status_code == 429:
                raise TransientLLMError(f"HTTP {exc.status_code}: {exc}") from exc
            raise PermanentLLMError(f"HTTP {exc.status_code}: {exc}") from exc

        if not response.choices:
            raise TransientLLMError("Response contained no choices")
        choice = response.choices[0]
        usage = response.usage
        return LLMResult(
            text=choice.message.content or "",
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
            reasoning_tokens=getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0,
        )


def _is_out_of_credit(exc: openai.RateLimitError) -> bool:
    """A 429 for an empty balance never clears by waiting, unlike a real rate limit."""
    codes = {getattr(exc, "code", None)}
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        codes.add(body.get("code"))
        codes.add(body.get("type"))
        if isinstance(body.get("error"), dict):
            codes.update({body["error"].get("code"), body["error"].get("type")})
    return bool(codes & {"insufficient_quota", "credit_balance_exhausted"})


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_BLOCKED = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "LANGUAGE"}


class GeminiProvider(LLMProvider):
    """Google Gemini API (AI Studio keys) through its REST generateContent endpoint."""

    name = "gemini"

    def __init__(self, settings: Settings):
        self.model = settings.llm_model
        self.settings = settings
        self.url = f"{(settings.llm_base_url or GEMINI_BASE_URL).rstrip('/')}/models/{self.model}:generateContent"
        self.client = httpx.AsyncClient(
            headers={"x-goog-api-key": settings.llm_api_key},
            timeout=httpx.Timeout(settings.request_timeout_s, connect=20),
        )

    async def check_key(self) -> None:
        base = (self.settings.llm_base_url or GEMINI_BASE_URL).rstrip("/")
        try:
            response = await self.client.get(f"{base}/models", params={"pageSize": 1})
        except httpx.HTTPError as exc:
            raise TransientLLMError(f"Could not reach Gemini to check the key: {exc}") from exc
        if response.status_code in (400, 401, 403):
            raise PermanentLLMError("The API key was refused. Check that it is copied completely and still active.")
        if response.status_code >= 300:
            raise TransientLLMError(f"Gemini answered HTTP {response.status_code} while checking the key")

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        config = {"maxOutputTokens": self.settings.max_output_tokens}
        if self.settings.temperature is not None:
            config["temperature"] = self.settings.temperature
        if self.settings.reasoning_effort:
            config["thinkingConfig"] = {"thinkingLevel": self.settings.reasoning_effort}
        if self.settings.image_detail in ("high", "original"):
            config["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": user_text},
                    {"inlineData": {"mimeType": image_mime(image_jpeg), "data": base64.b64encode(image_jpeg).decode("ascii")}},
                ],
            }],
            "generationConfig": config,
        }

        try:
            response = await self.client.post(self.url, json=body)
        except httpx.TimeoutException as exc:
            raise TransientLLMError(f"Gemini timeout: {exc}") from exc
        except httpx.TransportError as exc:
            raise TransientLLMError(f"Gemini connection error: {exc}") from exc
        if response.status_code != 200:
            raise _gemini_error(response)

        data = response.json()
        usage = data.get("usageMetadata") or {}
        candidates = data.get("candidates") or []
        if not candidates:
            if (data.get("promptFeedback") or {}).get("blockReason"):
                return LLMResult(text="", finish_reason="content_filter")
            raise TransientLLMError("Gemini response contained no candidates")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        reason = candidate.get("finishReason") or "STOP"
        return LLMResult(
            text="".join(p.get("text", "") for p in parts if not p.get("thought")),
            finish_reason="length" if reason == "MAX_TOKENS" else "content_filter" if reason in GEMINI_BLOCKED else "stop",
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
            cached_tokens=usage.get("cachedContentTokenCount", 0),
            reasoning_tokens=usage.get("thoughtsTokenCount", 0),
        )


def _gemini_error(response: httpx.Response) -> Exception:
    try:
        error = response.json().get("error") or {}
    except ValueError:
        error = {}
    status = response.status_code
    message = f"Gemini HTTP {status} {error.get('status', '')}: {error.get('message', response.text[:300])}"
    if status == 429:
        # "limit: 0" = this model is not in the key's plan at all; a per-day quota will not refill within our retries
        text = error.get("message", "")
        if "limit: 0" in text or "PerDay" in str(error.get("details", "")):
            return PermanentLLMError(
                "The Gemini key has no quota left for this model (free-tier or daily limit). "
                "Enable billing, wait for the daily reset, or set GEMINI_MODEL to another model. " + message
            )
        return TransientLLMError(message, retry_after=_gemini_retry_delay(error))
    if status >= 500 or status == 408:
        return TransientLLMError(message)
    return PermanentLLMError(message)  # 400 bad request / invalid key, 403 permission, 404 unknown model


def _gemini_retry_delay(error: dict) -> Optional[float]:
    for detail in error.get("details") or []:
        match = re.fullmatch(r"([\d.]+)s", str(detail.get("retryDelay", "")))
        if match:
            return float(match.group(1))
    return None


CLAUDE_STOP_REASONS = {"max_tokens": "length", "refusal": "content_filter"}
# Models whose refusals can be re-run server-side on another model (fallbacks: "default", Claude API only)
CLAUDE_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class ClaudeProvider(LLMProvider):
    """Anthropic Claude through the official SDK's Messages API."""

    name = "claude"

    def __init__(self, settings: Settings):
        self.model = settings.llm_model
        self.settings = settings
        self.client = anthropic.AsyncAnthropic(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.request_timeout_s,
            max_retries=0,  # retries are handled by the worker so they are visible per page
        )

    async def check_key(self) -> None:
        try:
            await self.client.models.list(limit=1)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise PermanentLLMError("The API key was refused. Check that it is copied completely and still active.") from exc
        except anthropic.APIError as exc:
            raise TransientLLMError(f"Could not reach Claude to check the key: {exc}") from exc

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        kwargs = {
            "model": self.model,
            "max_tokens": self.settings.max_output_tokens,
            # Claude only caches what is marked: the system prompt is the same for every page
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image_mime(image_jpeg),
                            "data": base64.standard_b64encode(image_jpeg).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }],
        }
        # Current Claude models think adaptively and reject temperature, so effort is the only knob
        if self.settings.reasoning_effort:
            kwargs["output_config"] = {"effort": self.settings.reasoning_effort}
        if self.model in CLAUDE_FALLBACK_MODELS and not self.settings.llm_base_url:
            kwargs["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
            kwargs["extra_body"] = {"fallbacks": "default"}

        try:
            response = await self.client.messages.create(**kwargs)
        except anthropic.RateLimitError as exc:
            raise TransientLLMError(f"RateLimitError: {exc}", retry_after=_retry_after_header(exc.response)) from exc
        except (anthropic.APITimeoutError, anthropic.APIConnectionError, anthropic.InternalServerError) as exc:
            raise TransientLLMError(f"{type(exc).__name__}: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code == 402 or "credit balance" in str(exc).lower():
                raise PermanentLLMError(
                    "The Anthropic account has no credits left. Add credits, then use Retry failed pages."
                ) from exc
            if exc.status_code >= 500 or exc.status_code == 429:
                raise TransientLLMError(f"HTTP {exc.status_code}: {exc}") from exc
            raise PermanentLLMError(f"{type(exc).__name__}: {exc}") from exc

        cache_read = response.usage.cache_read_input_tokens or 0
        return LLMResult(
            text="".join(block.text for block in response.content if block.type == "text"),
            finish_reason=CLAUDE_STOP_REASONS.get(response.stop_reason, "stop"),
            prompt_tokens=response.usage.input_tokens + cache_read + (response.usage.cache_creation_input_tokens or 0),
            completion_tokens=response.usage.output_tokens,
            cached_tokens=cache_read,
        )


def _retry_after_header(response: httpx.Response) -> Optional[float]:
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        return None


class MockProvider(LLMProvider):
    """No network. Echoes the GoodNotes text layer so the UI and pipeline can be tried without an API key."""

    name = "mock"
    model = "mock"

    async def transcribe(self, image_jpeg: bytes, user_text: str) -> LLMResult:
        await asyncio.sleep(0.8)
        hint = ""
        if "<recognition_hint>" in user_text:
            hint = user_text.split("<recognition_hint>\n", 1)[1].split("\n</recognition_hint>", 1)[0]
        text = "[mock provider: GoodNotes text layer shown]\n\n" + (hint or "(this page has no text layer)")
        return LLMResult(text=text, finish_reason="stop")


def make_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockProvider()
    if settings.llm_provider in ("openai", "vllm"):
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings)
    if settings.llm_provider == "claude":
        return ClaudeProvider(settings)
    raise ValueError(f"Unknown LLM_PROVIDER {settings.llm_provider!r} (use auto, openai, gemini, claude, vllm or mock)")
