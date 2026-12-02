"""Runtime configuration, read once from environment variables.

Every setting has a working default so the service runs with no configuration
at all. The only optional setting that changes behaviour is LLM_API_KEY.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Everything the app needs to know about its environment."""

    docs_dir: Path
    chunk_chars: int
    chunk_overlap: int
    default_top_k: int
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_timeout: float

    @property
    def llm_enabled(self) -> bool:
        """True when an OpenAI-compatible endpoint has been configured."""
        return bool(self.llm_api_key)


def load_settings() -> Settings:
    docs_dir = os.getenv("DOCS_DIR", "").strip()
    return Settings(
        docs_dir=Path(docs_dir) if docs_dir else PROJECT_ROOT / "data" / "docs",
        chunk_chars=_int("CHUNK_CHARS", 700),
        chunk_overlap=_int("CHUNK_OVERLAP", 120),
        default_top_k=_int("TOP_K", 4),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=(os.getenv("LLM_BASE_URL", "").strip() or "https://api.openai.com/v1").rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "").strip() or "gpt-4o-mini",
        llm_timeout=_float("LLM_TIMEOUT", 30.0),
    )


settings = load_settings()
