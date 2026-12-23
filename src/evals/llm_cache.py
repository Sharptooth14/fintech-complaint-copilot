"""Eval-mode model wrapper: Gemini response cache, spend guard and request recorder.

`copilot.models` wraps every Gemini model it builds in `EvalLlm` when `EVAL_CACHE_DIR` is set:

- **Cache.** key = sha256(model id + request contents + generation config); value = the raw
  `LlmResponse` list. A hit never calls the API. Function-call ids (random per run) are left out
  of the key, so a replayed conversation produces the same keys on every run.
- **Spend guard.** A process makes at most `EVAL_MAX_UNCACHED` live calls; the next one raises
  `SpendLimitExceeded` (not an overload error, so no fallback model is tried) to protect the
  free-tier daily quota.
- **Pacing and retries.** Live calls are spaced to `EVAL_RPM` per minute. A 429 on a per-minute
  quota is retried after the server's `retryDelay`, an overloaded model (500/503/504) after
  15/30/45 s, up to 3 times. A per-day quota 429 is raised at once: waiting would take hours.
- **Recorder.** `recording()` collects the text of every request that reaches the wrapper
  (system instruction, contents, tool results): what the model actually reads. The safety eval
  checks it for PII.

The wrapper sits outside `FallbackLlm`, so a response that came from the fallback model is
cached under the primary's key and replayed without touching either model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors

from copilot.callbacks import request_text

log = logging.getLogger(__name__)

_VOLATILE_KEYS = frozenset({"id"})  # function_call.id / function_response.id: random per run
_CONFIG_EXCLUDE = {"http_options"}
RATE_LIMIT_RETRIES = 3
OVERLOAD_CODES = frozenset({500, 503, 504})
MAX_RETRY_DELAY_S = 70.0


class SpendLimitExceeded(RuntimeError):
    """More uncached model calls than `EVAL_MAX_UNCACHED` in this process."""


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0  # live calls made (successful or not)
    stored: int = 0
    blocked: int = 0  # calls refused by the spend guard
    retried: int = 0  # per-minute 429s and overloads retried
    by_model: dict[str, dict[str, int]] = field(default_factory=dict)

    def bump(self, model: str, kind: str) -> None:
        setattr(self, kind, getattr(self, kind) + 1)
        row = self.by_model.setdefault(model, {})
        row[kind] = row.get(kind, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "stored": self.stored,
            "blocked": self.blocked,
            "retried": self.retried,
            "by_model": self.by_model,
        }


STATS = CacheStats()
_recorders: list[list[str]] = []


def reset_stats() -> None:
    global STATS
    STATS = CacheStats()


@contextmanager
def recording() -> Iterator[list[str]]:
    """Collect the text of every model request made inside the block."""
    sink: list[str] = []
    _recorders.append(sink)
    try:
        yield sink
    finally:
        _recorders.remove(sink)


def _strip_volatile(value: Any, inside_call: bool = False) -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if inside_call and k in _VOLATILE_KEYS:
                continue
            out[k] = _strip_volatile(v, inside_call or k in ("function_call", "function_response"))
        return out
    if isinstance(value, list):
        return [_strip_volatile(v, inside_call) for v in value]
    return value


def cache_key(model: str, request: LlmRequest) -> str:
    contents = [c.model_dump(mode="json", exclude_none=True) for c in request.contents]
    config = (
        request.config.model_dump(mode="json", exclude_none=True, exclude=_CONFIG_EXCLUDE)
        if request.config
        else {}
    )
    payload = json.dumps(
        {"model": model, "contents": _strip_volatile(contents), "config": config},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def retry_delay(exc: BaseException, attempt: int) -> float | None:
    """Seconds to wait before retrying a transient error; None if it is not retryable."""
    if not isinstance(exc, errors.APIError):
        return None
    if exc.code in OVERLOAD_CODES:
        return 15.0 * (attempt + 1)
    if exc.code != 429:
        return None
    details = exc.details if isinstance(exc.details, dict) else {}
    delay = 30.0
    for item in (details.get("error") or {}).get("details") or []:
        for v in item.get("violations") or []:
            if "PerDay" in str(v.get("quotaId", "")):
                return None
        m = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(item.get("retryDelay", "")))
        if m:
            delay = float(m.group(1))
    return min(delay + 1.0, MAX_RETRY_DELAY_S)


class Pacer:
    """Spaces live calls at least `60 / rpm` seconds apart (process-wide, per event loop)."""

    def __init__(self) -> None:
        self.next_at = 0.0
        self._locks: dict[int, asyncio.Lock] = {}

    async def wait(self, rpm: int) -> None:
        if rpm <= 0:
            return
        lock = self._locks.setdefault(id(asyncio.get_running_loop()), asyncio.Lock())
        async with lock:
            now = time.monotonic()
            if self.next_at > now:
                await asyncio.sleep(self.next_at - now)
            self.next_at = max(now, self.next_at) + 60.0 / rpm


PACER = Pacer()


class ResponseCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> list[LlmResponse] | None:
        path = self._path(key)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return [LlmResponse.model_validate(r) for r in data["responses"]]

    def put(self, key: str, model: str, responses: list[LlmResponse]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "model": model,
            "responses": [r.model_dump(mode="json", exclude_none=True) for r in responses],
        }
        # Write then rename: parallel eval workers never read a half-written file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        os.replace(tmp, path)


def cacheable(responses: list[LlmResponse]) -> bool:
    return bool(responses) and not any(r.error_code for r in responses)


class EvalLlm(BaseLlm):
    """Wraps a model with the response cache, spend guard and request recorder."""

    inner: BaseLlm
    cache_dir: Path
    max_uncached: int = 150
    rpm: int = 0

    @property
    def capabilities(self) -> LlmCapabilities:
        return self.inner.capabilities

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if _recorders:
            text = request_text(llm_request)
            for sink in _recorders:
                sink.append(text)
        cache = ResponseCache(self.cache_dir)
        key = cache_key(self.model, llm_request)
        cached = cache.get(key)
        if cached is not None:
            STATS.bump(self.model, "hits")
            for response in cached:
                yield response
            return
        if STATS.misses >= self.max_uncached:
            STATS.bump(self.model, "blocked")
            raise SpendLimitExceeded(
                f"spend guard: {self.max_uncached} uncached model calls already made "
                "(EVAL_MAX_UNCACHED)"
            )
        STATS.bump(self.model, "misses")
        # Collect the whole reply and store it before yielding: if the caller raises on it (an
        # invalid structured output, say), the generator is closed at the yield, and storing
        # after the loop would lose the response and spend the call again on every rerun.
        responses: list[LlmResponse] = []
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            await PACER.wait(self.rpm)
            responses = []
            try:
                async for response in self.inner.generate_content_async(llm_request, stream):
                    responses.append(response)
                break
            except Exception as exc:
                delay = retry_delay(exc, attempt)
                if delay is None or attempt == RATE_LIMIT_RETRIES:
                    raise
                log.warning("%s on %s; retrying in %.0f s", type(exc).__name__, self.model, delay)
                STATS.bump(self.model, "retried")
                await asyncio.sleep(delay)
        if cacheable(responses):
            cache.put(key, self.model, responses)
            STATS.bump(self.model, "stored")
        for response in responses:
            yield response
