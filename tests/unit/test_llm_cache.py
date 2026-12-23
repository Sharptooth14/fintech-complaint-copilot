"""Eval response cache, spend guard and recorder (P5.6)."""

import asyncio
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors, types
from pydantic import Field

from common.config import Settings
from copilot.models import agent_model, bulk_model, triage_fallback_model, triage_model
from evals import llm_cache
from evals.llm_cache import EvalLlm, SpendLimitExceeded, cache_key, recording, retry_delay


class Counting(BaseLlm):
    calls: list[str] = Field(default_factory=list)
    error_code: str | None = None

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls.append(str(llm_request.contents[-1].parts[0].text))  # type: ignore[index]
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text=f"reply {len(self.calls)}")]
            ),
            error_code=self.error_code,
            custom_metadata={"fallback_model": "lite"},
        )


@pytest.fixture(autouse=True)
def fresh_stats() -> Iterator[None]:
    llm_cache.reset_stats()
    yield
    llm_cache.reset_stats()


def request(text: str, call_id: str = "adk-1") -> LlmRequest:
    return LlmRequest(
        model="flash",
        contents=[
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(id=call_id, name="search", args={"q": 1})
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call_id, name="search", response={"ok": True}
                        )
                    )
                ],
            ),
            types.Content(role="user", parts=[types.Part(text=text)]),
        ],
        config=types.GenerateContentConfig(
            temperature=0, http_options=types.HttpOptions(timeout=1000)
        ),
    )


def run(llm: BaseLlm, req: LlmRequest) -> list[LlmResponse]:
    async def go() -> list[LlmResponse]:
        return [r async for r in llm.generate_content_async(req)]

    return asyncio.run(go())


def wrapped(tmp_path: Path, inner: Counting, max_uncached: int = 150) -> EvalLlm:
    return EvalLlm(model="flash", inner=inner, cache_dir=tmp_path, max_uncached=max_uncached)


def test_key_ignores_function_call_ids_and_http_options() -> None:
    a = request("hello", call_id="adk-aaa")
    b = request("hello", call_id="adk-bbb")
    b.config.http_options = types.HttpOptions(timeout=5)
    assert cache_key("flash", a) == cache_key("flash", b)


def test_key_changes_with_model_text_and_config() -> None:
    base = cache_key("flash", request("hello"))
    assert cache_key("lite", request("hello")) != base
    assert cache_key("flash", request("hello!")) != base
    other = request("hello")
    other.config.temperature = 0.5
    assert cache_key("flash", other) != base


def test_second_call_is_a_hit_and_replays_the_response(tmp_path: Path) -> None:
    inner = Counting(model="flash", calls=[])
    llm = wrapped(tmp_path, inner)
    first = run(llm, request("hello"))
    second = run(wrapped(tmp_path, inner), request("hello", call_id="adk-other"))
    assert inner.calls == ["hello"]  # one live call only
    assert second[0].content == first[0].content
    assert second[0].custom_metadata == {"fallback_model": "lite"}
    stats = llm_cache.STATS.as_dict()
    assert (stats["hits"], stats["misses"], stats["stored"]) == (1, 1, 1)
    assert stats["by_model"]["flash"] == {"misses": 1, "stored": 1, "hits": 1}


def test_error_responses_are_not_cached(tmp_path: Path) -> None:
    inner = Counting(model="flash", calls=[], error_code="MAX_TOKENS")
    llm = wrapped(tmp_path, inner)
    run(llm, request("hello"))
    run(llm, request("hello"))
    assert len(inner.calls) == 2
    assert llm_cache.STATS.stored == 0


def test_spend_guard_blocks_uncached_calls_but_not_hits(tmp_path: Path) -> None:
    inner = Counting(model="flash", calls=[])
    llm = wrapped(tmp_path, inner, max_uncached=1)
    run(llm, request("one"))
    with pytest.raises(SpendLimitExceeded, match="EVAL_MAX_UNCACHED"):
        run(llm, request("two"))
    assert run(llm, request("one"))  # cached: still allowed
    assert inner.calls == ["one"]
    assert llm_cache.STATS.blocked == 1


def test_recorder_sees_every_request_including_hits(tmp_path: Path) -> None:
    llm = wrapped(tmp_path, Counting(model="flash", calls=[]))
    with recording() as seen:
        run(llm, request("first"))
        run(llm, request("first"))
    run(llm, request("after"))
    assert len(seen) == 2
    assert all("first" in t and '"ok": true' in t for t in seen)


def test_factory_wraps_gemini_only_when_cache_dir_set(tmp_path: Path) -> None:
    key = {"google_api_key": "k"}  # pragma: allowlist secret
    off = Settings(_env_file=None, **key)  # type: ignore[arg-type]
    assert not isinstance(agent_model(off), EvalLlm)
    on = Settings(_env_file=None, eval_cache_dir=tmp_path, eval_max_uncached=7, **key)  # type: ignore[arg-type]
    for model in (agent_model(on), bulk_model(on), triage_model(on), triage_fallback_model(on)):
        assert isinstance(model, EvalLlm)
        assert model.cache_dir == tmp_path and model.max_uncached == 7
    local = Settings(
        _env_file=None,
        eval_cache_dir=tmp_path,
        triage_model="openai/complaint-triage",
        triage_api_base="http://localhost:8080/v1",
        **key,
    )  # type: ignore[arg-type]
    assert not isinstance(triage_model(local), EvalLlm)


# ---- pacing and per-minute 429 retries -------------------------------------------------------


def quota_error(quota_id: str, delay: str = "2s") -> errors.APIError:
    return errors.APIError(
        429,
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id}],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
                ]
            }
        },
    )


def test_retry_delay_per_minute_overload_and_per_day() -> None:
    assert retry_delay(quota_error("GenerateRequestsPerMinutePerProjectPerModel", "48s"), 0) == 49
    assert retry_delay(quota_error("X", "500s"), 0) == 70  # capped
    assert retry_delay(quota_error("GenerateRequestsPerDayPerProjectPerModel"), 0) is None
    assert retry_delay(errors.APIError(429, {"error": {}}), 0) == 31  # no RetryInfo: 30 s
    assert retry_delay(errors.APIError(503, {"error": {}}), 0) == 15
    assert retry_delay(errors.APIError(504, {"error": {}}), 2) == 45
    assert retry_delay(errors.APIError(400, {"error": {}}), 0) is None
    assert retry_delay(ValueError("x"), 0) is None


class Flaky(BaseLlm):
    errors_left: list[Exception] = Field(default_factory=list)
    calls: int = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        if self.errors_left:
            raise self.errors_left.pop(0)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ok")]))


def test_per_minute_429_is_retried_then_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    monkeypatch.setattr(llm_cache.asyncio, "sleep", fake_sleep)
    inner = Flaky(model="lite", errors_left=[quota_error("PerMinute", "5s")])
    llm = EvalLlm(model="lite", inner=inner, cache_dir=tmp_path)
    assert run(llm, request("x"))[0].content.parts[0].text == "ok"  # type: ignore[union-attr,index]
    assert inner.calls == 2 and sleeps == [6.0]
    assert llm_cache.STATS.retried == 1 and llm_cache.STATS.stored == 1


def test_per_day_429_is_raised_at_once(tmp_path: Path) -> None:
    inner = Flaky(model="lite", errors_left=[quota_error("GenerateRequestsPerDay")])
    with pytest.raises(errors.APIError):
        run(EvalLlm(model="lite", inner=inner, cache_dir=tmp_path), request("x"))
    assert inner.calls == 1


def test_pacer_spaces_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    monkeypatch.setattr(llm_cache.asyncio, "sleep", fake_sleep)
    pacer = llm_cache.Pacer()

    async def go() -> None:
        for _ in range(3):
            await pacer.wait(rpm=60)
        await pacer.wait(rpm=0)  # disabled

    asyncio.run(go())
    # the fake sleep does not move the clock, so the waits add up: about 1 s, then 2 s
    assert len(sleeps) == 2
    assert 0.9 < sleeps[0] <= 1.0 and 1.9 < sleeps[1] <= 2.0


def test_response_is_stored_even_if_the_caller_raises_on_it(tmp_path: Path) -> None:
    inner = Counting(model="flash", calls=[])
    llm = wrapped(tmp_path, inner)

    async def consume_and_fail() -> None:
        async for _ in llm.generate_content_async(request("hello")):
            raise ValueError("invalid structured output")  # as ADK does on a bad schema

    with pytest.raises(ValueError):
        asyncio.run(consume_and_fail())
    run(llm, request("hello"))
    assert inner.calls == ["hello"]  # the rerun was a cache hit
    assert llm_cache.STATS.hits == 1
