import logging
import os
from pathlib import Path
from typing import Optional
from dotenv import dotenv_values, load_dotenv

logger = logging.getLogger("neuroroute.config")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
APP_BUILD_ID = "2.1.0-routing-fix"

PLACEHOLDER_KEYS = {
    "your_actual_groq_api_key",
    "your_groq_api_key",
    "your_own_key",
    "your-api-key",
    "your_api_key",
    "replace_me",
    "changeme",
    "none",
    "null",
}

_last_env_mtime: Optional[float] = None


def is_configured_api_key(key: Optional[str]) -> bool:
    """Return True if an API key is present and not an obvious placeholder."""
    if not key:
        return False
    cleaned = key.strip().strip('"').strip("'")
    if not cleaned or len(cleaned) < 10:
        return False
    if cleaned.lower() in PLACEHOLDER_KEYS:
        return False
    if any(ch.isspace() for ch in cleaned):
        return False
    return True


def _clean_env_str(value: Optional[str], default: str = "") -> str:
    if value is None:
        return default
    cleaned = str(value).strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"'))
        or (cleaned.startswith("'") and cleaned.endswith("'"))
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned if cleaned else default


def _parse_int(value: Optional[str], default: int) -> int:
    try:
        return int(_clean_env_str(value, str(default)))
    except (TypeError, ValueError):
        return default


def _parse_float(value: Optional[str], default: float) -> float:
    try:
        return float(_clean_env_str(value, str(default)))
    except (TypeError, ValueError):
        return default


def load_config(env_path: Optional[Path] = None, override: bool = True) -> dict:
    """Load configuration from an explicit .env path regardless of working directory."""
    global GROQ_API_KEY, SMALL_MODEL, ADVANCED_MODEL, VISION_MODEL
    global APP_MODE, MAX_ESCALATIONS, REQUEST_TIMEOUT, API_BASE_URL
    global SMALL_MAX_COMPLETION_TOKENS, ADVANCED_MAX_COMPLETION_TOKENS
    global REASONING_EFFORT, ROUTING_SIMPLE_MAX_SCORE, ROUTING_COMPLEX_MIN_SCORE
    global CONFIDENCE_THRESHOLD, AUTO_ESCALATE, EMBEDDING_MODEL, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP, RAG_TOP_K
    global _last_env_mtime

    target_env = Path(env_path).resolve() if env_path else ENV_PATH
    env_file_values = {}
    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=override)
        env_file_values = dotenv_values(target_env)
        try:
            _last_env_mtime = target_env.stat().st_mtime
        except OSError:
            _last_env_mtime = None
    else:
        _last_env_mtime = None
        logger.warning("Environment file not found at %s; using process environment.", target_env)

    def _get(name: str, default: str = "") -> str:
        if override and name in env_file_values and env_file_values[name] is not None:
            return _clean_env_str(env_file_values[name], default)
        env_val = os.getenv(name)
        if env_val is not None and _clean_env_str(env_val, "") != "":
            return _clean_env_str(env_val, default)
        return _clean_env_str(env_file_values.get(name), default)

    GROQ_API_KEY = _get("GROQ_API_KEY", "")
    SMALL_MODEL = _get("SMALL_MODEL", "openai/gpt-oss-20b")
    ADVANCED_MODEL = _get("ADVANCED_MODEL", "openai/gpt-oss-120b")
    VISION_MODEL = _get("VISION_MODEL", "qwen/qwen3.8-27b")
    APP_MODE = _get("APP_MODE", "auto").lower()
    MAX_ESCALATIONS = max(0, _parse_int(_get("MAX_ESCALATIONS", "1"), 1))
    REQUEST_TIMEOUT = max(5, _parse_int(_get("REQUEST_TIMEOUT", "90"), 90))
    API_BASE_URL = _get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    SMALL_MAX_COMPLETION_TOKENS = max(256, _parse_int(_get("SMALL_MAX_COMPLETION_TOKENS", "2048"), 2048))
    ADVANCED_MAX_COMPLETION_TOKENS = max(512, _parse_int(_get("ADVANCED_MAX_COMPLETION_TOKENS", "4096"), 4096))
    REASONING_EFFORT = _get("REASONING_EFFORT", "").lower()
    ROUTING_SIMPLE_MAX_SCORE = max(0, _parse_int(_get("ROUTING_SIMPLE_MAX_SCORE", "2"), 2))
    ROUTING_COMPLEX_MIN_SCORE = max(1, _parse_int(_get("ROUTING_COMPLEX_MIN_SCORE", "3"), 3))
    CONFIDENCE_THRESHOLD = max(0.1, min(0.95, _parse_float(_get("CONFIDENCE_THRESHOLD", "0.72"), 0.72)))
    AUTO_ESCALATE = _get("AUTO_ESCALATE", "true").lower() in {"1", "true", "yes", "on"}
    EMBEDDING_MODEL = _get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RAG_CHUNK_SIZE = max(200, _parse_int(_get("RAG_CHUNK_SIZE", "800"), 800))
    RAG_CHUNK_OVERLAP = max(0, _parse_int(_get("RAG_CHUNK_OVERLAP", "150"), 150))
    RAG_TOP_K = max(1, _parse_int(_get("RAG_TOP_K", "4"), 4))

    logger.info(
        "Loaded config (env_exists=%s, api_key_configured=%s, small=%s, advanced=%s, app_mode=%s)",
        target_env.is_file(),
        is_configured_api_key(GROQ_API_KEY),
        SMALL_MODEL,
        ADVANCED_MODEL,
        APP_MODE,
    )

    return {
        "env_path": str(target_env),
        "env_exists": target_env.is_file(),
        "provider_configured": is_configured_api_key(GROQ_API_KEY),
        "small_model": SMALL_MODEL,
        "advanced_model": ADVANCED_MODEL,
        "vision_model": VISION_MODEL,
        "app_mode": APP_MODE,
        "max_escalations": MAX_ESCALATIONS,
        "request_timeout": REQUEST_TIMEOUT,
        "api_base_url": API_BASE_URL,
        "routing_simple_max_score": ROUTING_SIMPLE_MAX_SCORE,
        "routing_complex_min_score": ROUTING_COMPLEX_MIN_SCORE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "auto_escalate": AUTO_ESCALATE,
        "build_id": APP_BUILD_ID,
        "embedding_model": EMBEDDING_MODEL,
        "rag_chunk_size": RAG_CHUNK_SIZE,
        "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
        "rag_top_k": RAG_TOP_K,
    }


def refresh_if_env_changed() -> None:
    """Reload .env automatically if the file on disk was modified since last load."""
    if not ENV_PATH.is_file():
        return
    try:
        mtime = ENV_PATH.stat().st_mtime
    except OSError:
        return
    if _last_env_mtime is None or mtime != _last_env_mtime:
        load_config(ENV_PATH, override=True)


# Illustrative rates in USD per million tokens. Update using current provider pricing.
MODEL_PRICING = {
    "small": {"input": 0.05, "output": 0.08},
    "advanced": {"input": 0.59, "output": 0.79},
    "vision": {"input": 0.18, "output": 0.18},
}

load_config(ENV_PATH, override=True)
