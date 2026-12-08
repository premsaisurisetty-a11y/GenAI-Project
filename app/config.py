"""Central settings. Override any value with an environment variable of the same name."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader (no extra dependency). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #")[0].strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


_load_dotenv()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Fusion / uncertainty thresholds (tune these on validation papers, RC2)
    CONFIDENCE_TAU: float = field(default_factory=lambda: _env_float("CONFIDENCE_TAU", 0.55))
    CO_MARGIN_DELTA: float = field(default_factory=lambda: _env_float("CO_MARGIN_DELTA", 0.05))
    CO_MIN_SIMILARITY: float = field(default_factory=lambda: _env_float("CO_MIN_SIMILARITY", 0.10))

    # Fusion weights for each voter (only voters that are available are used)
    W_RULES: float = field(default_factory=lambda: _env_float("W_RULES", 1.0))
    W_CLASSIFIER: float = field(default_factory=lambda: _env_float("W_CLASSIFIER", 2.0))
    W_LLM: float = field(default_factory=lambda: _env_float("W_LLM", 1.5))

    # Paper-level audit rules
    MIN_HOT_SHARE: float = field(default_factory=lambda: _env_float("MIN_HOT_SHARE", 0.30))
    MAX_LEVEL_SHARE: float = field(default_factory=lambda: _env_float("MAX_LEVEL_SHARE", 0.50))
    BLUEPRINT_TOLERANCE: float = field(default_factory=lambda: _env_float("BLUEPRINT_TOLERANCE", 0.10))

    # Optional components
    CLASSIFIER_DIR: str = field(default_factory=lambda: os.environ.get("CLASSIFIER_DIR", "models/bloom-classifier"))
    SBERT_MODEL: str = field(default_factory=lambda: os.environ.get("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    USE_SBERT: bool = field(default_factory=lambda: os.environ.get("USE_SBERT", "1") == "1")
    LLM_MODEL: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    LLM_BASE_URL: str | None = field(default_factory=lambda: os.environ.get("LLM_BASE_URL"))
    LLM_API_KEY: str | None = field(default_factory=lambda: os.environ.get("LLM_API_KEY"))


settings = Settings()
