import hashlib
import logging
import threading
from typing import Dict, Optional, Tuple
import groq
from groq import Groq
from backend import config

logger = logging.getLogger("neuroroute.llm")

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: Dict[Tuple[int, str, float, int], Groq] = {}
_CLIENT_CACHE_MAX = 8


def _get_pooled_groq_client(api_key: str, timeout: float, max_retries: int = 2) -> Tuple[Groq, bool]:
    """Reuse a thread-safe Groq HTTPX client pool when Groq class, key, and timeout match."""
    key_digest = hashlib.sha256((api_key or "").encode("utf-8", errors="ignore")).hexdigest()[:16]
    cache_key = (id(Groq), key_digest, float(timeout), int(max_retries))
    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached, True
        client = Groq(
            api_key=api_key,
            timeout=float(timeout),
            max_retries=int(max_retries),
        )
        if len(_CLIENT_CACHE) >= _CLIENT_CACHE_MAX:
            _CLIENT_CACHE.pop(next(iter(_CLIENT_CACHE)))
        _CLIENT_CACHE[cache_key] = client
        return client, False


class ConfigurationError(RuntimeError):
    """Raised when live LLM inference is requested without valid provider configuration."""


class LLMProviderError(RuntimeError):
    """Raised when the upstream Groq API call fails or returns an unusable response."""


def _is_reasoning_model(model_id: str) -> bool:
    name = (model_id or "").lower()
    return "gpt-oss" in name or "qwen3" in name or "deepseek" in name


class LLMEngine:
    def __init__(self, force_demo: bool = False):
        config.refresh_if_env_changed()
        self.force_demo = bool(force_demo) or config.APP_MODE == "demo"
        self.key_configured = config.is_configured_api_key(config.GROQ_API_KEY)

        self.client_cache_hit = False

        if self.force_demo:
            self.live = False
            self.client = None
        elif self.key_configured:
            self.live = True
            self.client, self.client_cache_hit = _get_pooled_groq_client(
                config.GROQ_API_KEY,
                timeout=float(config.REQUEST_TIMEOUT),
                max_retries=2,
            )
        else:
            self.live = False
            self.client = None

    def ensure_ready(self) -> None:
        """Raise ConfigurationError if live mode is expected but API key is missing/invalid."""
        if not self.force_demo and not self.key_configured:
            raise ConfigurationError(
                "No valid GROQ_API_KEY is configured. Set GROQ_API_KEY in .env "
                "or enable Demo Mode explicitly to run simulated responses."
            )

    def _model_for_tier(self, tier: str) -> str:
        if tier == "advanced":
            return config.ADVANCED_MODEL
        if tier == "vision":
            return config.VISION_MODEL
        return config.SMALL_MODEL

    def _completion_budget(self, tier: str) -> int:
        if tier == "advanced":
            return config.ADVANCED_MAX_COMPLETION_TOKENS
        return config.SMALL_MAX_COMPLETION_TOKENS

    def _call_groq(
        self,
        model: str,
        messages: list,
        max_completion_tokens: int,
        reasoning_effort: str = "",
    ):
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_completion_tokens": max_completion_tokens,
            "timeout": float(config.REQUEST_TIMEOUT),
        }
        if reasoning_effort and "gpt-oss" in model.lower():
            if reasoning_effort in {"low", "medium", "high"}:
                kwargs["reasoning_effort"] = reasoning_effort

        try:
            return self.client.chat.completions.create(**kwargs)
        except groq.AuthenticationError as exc:
            raise ConfigurationError(
                "Groq API authentication failed. Verify GROQ_API_KEY in .env is valid and active."
            ) from exc
        except groq.PermissionDeniedError as exc:
            raise LLMProviderError(
                f"Access denied by Groq API for model '{model}'. Check account permissions."
            ) from exc
        except groq.NotFoundError as exc:
            raise LLMProviderError(
                f"Model '{model}' was not found or is unavailable in your Groq account."
            ) from exc
        except groq.RateLimitError as exc:
            raise LLMProviderError(
                f"Groq API rate limit reached for '{model}'. Please wait briefly and retry."
            ) from exc
        except groq.APITimeoutError as exc:
            raise LLMProviderError(
                f"Groq API request timed out after {config.REQUEST_TIMEOUT}s for '{model}'."
            ) from exc
        except groq.APIConnectionError as exc:
            raise LLMProviderError(
                "Could not connect to the Groq API. Check your network connection and retry."
            ) from exc
        except groq.BadRequestError as exc:
            raise LLMProviderError(
                f"Groq API rejected the request for '{model}': {str(exc)[:220]}"
            ) from exc
        except groq.APIStatusError as exc:
            raise LLMProviderError(
                f"Groq API error (HTTP {getattr(exc, 'status_code', 'unknown')}) for '{model}': {str(exc)[:220]}"
            ) from exc
        except groq.GroqError as exc:
            raise LLMProviderError(f"Groq SDK error for '{model}': {str(exc)[:220]}") from exc

    def generate(
        self,
        prompt,
        tier="small",
        system=None,
        image_data_url=None,
        reasoning_effort: Optional[str] = None,
    ):
        if self.force_demo:
            return self._demo(prompt, tier), {
                "input_tokens": 0,
                "output_tokens": 0,
                "model": f"DEMO-{tier.upper()}",
                "mode": "demo",
            }

        self.ensure_ready()

        model = self._model_for_tier(tier)
        if not model:
            raise ConfigurationError(f"No model ID is configured for tier '{tier}' in .env.")

        messages = [
            {
                "role": "system",
                "content": system
                or "You are a helpful, accurate assistant. State uncertainty and do not invent sources.",
            }
        ]
        if image_data_url and tier == "vision":
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": prompt})

        max_tokens = self._completion_budget(tier)
        configured_effort = (config.REASONING_EFFORT or "").strip().lower()
        requested_effort = (reasoning_effort or "").strip().lower()
        effort = (configured_effort or requested_effort) if _is_reasoning_model(model) else ""
        logger.info("Invoking Groq model=%s tier=%s max_completion_tokens=%d", model, tier, max_tokens)

        response = self._call_groq(model, messages, max_tokens, reasoning_effort=effort)
        choice = response.choices[0]
        content = (getattr(choice.message, "content", None) or "").strip()
        finish_reason = getattr(choice, "finish_reason", None)

        usage = getattr(response, "usage", None)
        total_input = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
        total_output = getattr(usage, "completion_tokens", 0) or 0 if usage else 0

        # Reasoning models share max_completion_tokens between internal reasoning and final text.
        # If token limit was hit before emitting visible answer text, retry once with larger budget.
        if not content and finish_reason == "length":
            retry_tokens = min(8192, max(max_tokens * 2, 4096))
            retry_effort = "low" if "gpt-oss" in model.lower() else effort
            logger.warning(
                "Empty content with finish_reason=length for %s; retrying with max_completion_tokens=%d",
                model,
                retry_tokens,
            )
            response2 = self._call_groq(model, messages, retry_tokens, reasoning_effort=retry_effort)
            choice2 = response2.choices[0]
            content = (getattr(choice2.message, "content", None) or "").strip()
            usage2 = getattr(response2, "usage", None)
            if usage2:
                total_input += getattr(usage2, "prompt_tokens", 0) or 0
                total_output += getattr(usage2, "completion_tokens", 0) or 0

        if not content:
            raise LLMProviderError(
                f"Model '{model}' returned an empty response (finish_reason={finish_reason}). "
                "Try increasing MAX_COMPLETION_TOKENS or simplifying the prompt."
            )

        return content, {
            "input_tokens": total_input,
            "output_tokens": total_output,
            "model": model,
            "mode": "live",
        }

    def _demo(self, prompt, tier):
        q = prompt.strip()
        if "15 * 25" in q or "15×25" in q:
            return "15 × 25 = 375. This is a deterministic arithmetic result."
        return (
            f"[LOCAL DEMO — {tier.upper()} PATH]\n\n"
            f"I received your request: “{q[:500]}”\n\n"
            "The adaptive orchestration pipeline is running in explicit Demo Mode, so this response is simulated. "
            "Disable Demo Mode (with a valid GROQ_API_KEY in .env) to receive a real model-generated answer."
        )
