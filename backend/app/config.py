"""Settings loaded from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The packaged Mac app sets TRANSCRIBER_HOME (its folder in Application Support) and never reads a .env file.
PACKAGED = bool(os.environ.get("TRANSCRIBER_HOME", "").strip())
if not PACKAGED:
    load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _float_or_none(name: str, default: Optional[float]) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip()
    return float(raw) if raw else None


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


PROVIDERS = ("openai", "gemini", "claude", "vllm", "mock")
DEFAULT_MODELS = {
    "openai": "gpt-5.5",
    "gemini": "gemini-3.8-flash",
    "claude": "claude-opus-5-5",
    "vllm": "Qwen/Qwen2.5-VL-7B-Instruct",
    "mock": "mock",
}


def key_file(data_dir: Path) -> Path:
    """Where a key entered in the app is saved: next to the jobs folder, readable only by this user."""
    return data_dir.parent / "api_key"


def read_saved_key(data_dir: Path) -> str:
    try:
        return key_file(data_dir).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_key(data_dir: Path, api_key: str) -> None:
    path = key_file(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(api_key)
    os.replace(tmp, path)


def model_for(provider: str) -> str:
    # LLM_MODEL wins; otherwise each provider keeps its own model, so swapping the key needs no other edit
    return (
        os.environ.get("LLM_MODEL", "").strip()
        or os.environ.get(f"{provider.upper()}_MODEL", "").strip()
        or DEFAULT_MODELS[provider]
    )


def detect_provider(api_key: str) -> str:
    """Tell OpenAI, Gemini and Claude keys apart by their prefix, so switching only means pasting another key."""
    if api_key.startswith("sk-ant-"):
        return "claude"
    if api_key.startswith(("AIza", "AQ.")):
        return "gemini"
    if api_key.startswith("sk-"):
        return "openai"
    raise ValueError(
        "LLM_PROVIDER=auto could not recognise the key in LLM_API_KEY "
        "(expected sk-... for OpenAI, AIza... or AQ.... for Gemini, sk-ant-... for Claude). "
        "Set LLM_PROVIDER explicitly."
    )


@dataclass(frozen=True)
class Settings:
    # Provider: "openai", "gemini", "claude", "vllm" (any OpenAI-compatible server) or "mock" (no API calls)
    llm_provider: str
    llm_base_url: Optional[str]
    llm_api_key: str
    llm_model: str
    temperature: Optional[float]
    # low | medium | high. Sent as reasoning_effort (OpenAI), thinkingLevel (Gemini) or effort (Claude)
    reasoning_effort: Optional[str]
    max_output_tokens: int
    image_detail: str
    request_timeout_s: int

    # Concurrency: N calls in flight across all users, M per job
    global_concurrency: int
    per_job_concurrency: int
    max_attempts: int

    # Preprocessing
    render_dpi: int
    image_format: str  # "jpeg" or "png" (lossless, larger)
    jpeg_quality: int
    split_mode: str  # "auto" (split only when output is cut off), "always", "never"
    use_text_layer_hint: bool
    # Second pass that compares the transcription's spelling with zoomed tiles of the page (OpenAI / vLLM only)
    proofread: bool
    proofread_dpi: int

    # Storage
    data_dir: Path
    max_upload_mb: int
    job_ttl_hours: int

    @property
    def needs_key(self) -> bool:
        """True until an API key is set (in .env or entered in the app). Uploads wait for it."""
        return self.llm_provider in ("openai", "gemini", "claude") and self.llm_api_key in ("", "EMPTY")


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("DATA_DIR", "").strip() or PROJECT_ROOT / "data" / "jobs")
    api_key = next(
        (
            os.environ[name].strip()
            for name in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY")
            if os.environ.get(name, "").strip()
        ),
        "",
    ) or read_saved_key(data_dir) or "EMPTY"
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower() or "auto"
    provider = {"anthropic": "claude", "google": "gemini"}.get(provider, provider)
    if provider == "auto":
        # No key yet: start anyway and let the app ask for one
        provider = "openai" if api_key == "EMPTY" else detect_provider(api_key)
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r} (use auto, {', '.join(PROVIDERS)})")

    base_url = os.environ.get("LLM_BASE_URL", "").strip() or None
    if provider == "vllm" and not base_url:
        base_url = "http://localhost:8000/v1"
    model = model_for(provider)

    return Settings(
        llm_provider=provider,
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_model=model,
        temperature=_float_or_none("LLM_TEMPERATURE", 0.0),
        reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "").strip().lower() or None,
        max_output_tokens=_int("LLM_MAX_OUTPUT_TOKENS", 8192),
        image_detail=os.environ.get("LLM_IMAGE_DETAIL", "high").strip() or "high",
        request_timeout_s=_int("LLM_TIMEOUT_S", 180),
        global_concurrency=max(1, _int("GLOBAL_CONCURRENCY", 6)),
        per_job_concurrency=max(1, _int("PER_JOB_CONCURRENCY", 3)),
        max_attempts=max(1, _int("MAX_ATTEMPTS", 3)),
        render_dpi=_int("RENDER_DPI", 200),
        image_format="png" if os.environ.get("IMAGE_FORMAT", "jpeg").strip().lower() == "png" else "jpeg",
        jpeg_quality=_int("JPEG_QUALITY", 90),
        split_mode=os.environ.get("SPLIT_MODE", "auto").strip().lower() or "auto",
        use_text_layer_hint=_bool("USE_TEXT_LAYER_HINT", False),
        proofread=_bool("PROOFREAD", False),
        proofread_dpi=_int("PROOFREAD_DPI", 400),
        data_dir=data_dir,
        max_upload_mb=_int("MAX_UPLOAD_MB", 200),
        job_ttl_hours=_int("JOB_TTL_HOURS", 72),
    )


settings = load_settings()
