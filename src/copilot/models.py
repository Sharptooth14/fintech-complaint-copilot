"""Model factory. Every model name and endpoint comes from Settings, so switching triage between
Gemini and a local OpenAI-compatible server (llama.cpp) needs no code change.

- `agent_model()`: `GEMINI_MODEL` for the investigator and drafter, wrapped in `FallbackLlm` so an
  overloaded Flash (503/504/429) falls back to `GEMINI_FALLBACK_MODEL` (ADR 0001 §4).
- `triage_model()`: `TRIAGE_MODEL="gemini/<id>"` gives Gemini; anything else is passed to LiteLLM
  with `TRIAGE_API_BASE` (e.g. `openai/complaint-triage` on llama-server).
- `bulk_model()`: `GEMINI_BULK_MODEL` for summaries and fact extraction.

The genai client is built here, not by ADK, so the key comes from Settings (ADK would read
`os.environ`) and every call has an explicit timeout and retry policy: the SDK default retries
an overloaded model for minutes (P4.2).

With `EVAL_CACHE_DIR` set (evals only), each Gemini model returned here is wrapped in
`evals.llm_cache.EvalLlm`: response cache, spend guard and request recorder. The local triage
model is never cached: evals of it must exercise the real server.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator

from google.adk.models import Gemini
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import Client, errors, types
from pydantic import PrivateAttr

from common.config import Settings, get_settings

GEMINI_PREFIX = "gemini/"
FALLBACK_CODES = frozenset({429, 500, 503, 504})


def is_overload(exc: BaseException) -> bool:
    """True for errors worth retrying on another model: overload, quota, deadline."""
    if isinstance(exc, errors.APIError):
        return exc.code in FALLBACK_CODES
    return isinstance(exc, TimeoutError)


def genai_client(settings: Settings, *, attempts: int) -> Client:
    if settings.google_api_key is None:
        raise RuntimeError("GOOGLE_API_KEY is not set (see .env.example)")
    return Client(
        api_key=settings.google_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=settings.gemini_timeout_s * 1000,
            retry_options=types.HttpRetryOptions(attempts=attempts, initial_delay=1.0),
        ),
    )


class FallbackLlm(BaseLlm):
    """Calls `primary`; on an overload error before any output, repeats the call on `fallback`.

    After an overload the primary is skipped for `cooldown_s`, so one busy spell does not add a
    failed round trip to every later call of the case (seen live: 5 calls, ~20 s wasted).
    """

    primary: BaseLlm
    fallback: BaseLlm
    cooldown_s: float = 120.0
    _primary_down_until: float = PrivateAttr(default=0.0)

    @property
    def capabilities(self) -> LlmCapabilities:
        return self.primary.capabilities

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        # Normally primary then fallback; during the cooldown the fallback goes first, but the
        # primary still gets a try if the fallback is overloaded too (both can be, briefly).
        cooling = time.monotonic() < self._primary_down_until
        order = [self.fallback, self.primary] if cooling else [self.primary, self.fallback]
        for i, model in enumerate(order):
            request = llm_request.model_copy(update={"model": model.model})
            yielded = False
            try:
                async for response in model.generate_content_async(request, stream):
                    if model is self.fallback:
                        if response.custom_metadata is None:
                            response.custom_metadata = {}
                        response.custom_metadata["fallback_model"] = model.model
                    yielded = True
                    yield response
                return
            except Exception as exc:
                if yielded or not is_overload(exc) or i == len(order) - 1:
                    raise
                if model is self.primary:
                    self._primary_down_until = time.monotonic() + self.cooldown_s


def gemini(model: str, settings: Settings, *, attempts: int = 2) -> Gemini:
    return Gemini(model=model, client=genai_client(settings, attempts=attempts))


def eval_wrap(model: BaseLlm, settings: Settings) -> BaseLlm:
    """`model` itself, or wrapped in the eval cache when `EVAL_CACHE_DIR` is set."""
    if settings.eval_cache_dir is None:
        return model
    from evals.llm_cache import EvalLlm

    return EvalLlm(
        model=model.model,
        inner=model,
        cache_dir=settings.eval_cache_dir,
        max_uncached=settings.eval_max_uncached,
        rpm=settings.eval_rpm,
    )


def agent_model(settings: Settings | None = None) -> BaseLlm:
    s = settings or get_settings()
    if not s.gemini_fallback_model or s.gemini_fallback_model == s.gemini_model:
        return eval_wrap(gemini(s.gemini_model, s), s)
    # The fallback is the retry, so the primary gets a single attempt.
    return eval_wrap(
        FallbackLlm(
            model=s.gemini_model,
            primary=gemini(s.gemini_model, s, attempts=1),
            fallback=gemini(s.gemini_fallback_model, s),
        ),
        s,
    )


def bulk_model(settings: Settings | None = None) -> BaseLlm:
    s = settings or get_settings()
    return eval_wrap(gemini(s.gemini_bulk_model, s), s)


def triage_model(settings: Settings | None = None) -> BaseLlm:
    s = settings or get_settings()
    name = s.triage_model
    if name.startswith(GEMINI_PREFIX):
        return eval_wrap(gemini(name.removeprefix(GEMINI_PREFIX), s), s)
    if not s.triage_api_base:
        raise RuntimeError(f"TRIAGE_MODEL={name} needs TRIAGE_API_BASE")
    return LiteLlm(
        model=name,
        api_base=s.triage_api_base,
        api_key="not-needed",  # pragma: allowlist secret - local llama-server ignores it
        timeout=s.gemini_timeout_s,
    )


def triage_fallback_model(settings: Settings | None = None) -> BaseLlm:
    """Gemini model used when the triage model keeps returning invalid JSON (P4.7)."""
    s = settings or get_settings()
    return eval_wrap(gemini(s.gemini_bulk_model, s), s)
