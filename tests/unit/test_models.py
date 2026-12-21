"""Model factory (P4.5): backend chosen by env, Flash -> Flash-Lite fallback."""

import asyncio
from collections.abc import AsyncGenerator

import pytest
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors, types
from pydantic import Field

from common.config import Settings
from copilot.models import FallbackLlm, agent_model, is_overload, triage_model

KEY = {"google_api_key": "test-key"}  # pragma: allowlist secret


def settings(**kw: object) -> Settings:
    return Settings(_env_file=None, **{**KEY, **kw})  # type: ignore[arg-type]


def test_triage_on_gemini_by_default() -> None:
    m = triage_model(settings(triage_model="gemini/gemini-3.5-flash-lite"))
    assert isinstance(m, Gemini) and m.model == "gemini-3.5-flash-lite"


def test_triage_switches_to_local_server_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_MODEL", "openai/complaint-triage")
    monkeypatch.setenv("TRIAGE_API_BASE", "http://localhost:8080/v1")
    m = triage_model(settings())
    assert isinstance(m, LiteLlm)
    assert m.model == "openai/complaint-triage"
    assert m._additional_args["api_base"] == "http://localhost:8080/v1"


def test_local_triage_needs_api_base() -> None:
    with pytest.raises(RuntimeError, match="TRIAGE_API_BASE"):
        triage_model(settings(triage_model="openai/complaint-triage", triage_api_base=None))


def test_missing_key_is_a_clear_error() -> None:
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        triage_model(Settings(_env_file=None, google_api_key=None))  # type: ignore[call-arg]


def test_agent_model_wraps_fallback_only_when_configured() -> None:
    m = agent_model(settings(gemini_model="gemini-3.5-flash"))
    assert isinstance(m, FallbackLlm)
    assert (m.model, m.primary.model, m.fallback.model) == (
        "gemini-3.5-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    )
    # A schema with tools still uses ADK's set_model_response path on the Gemini API.
    assert m.capabilities == m.primary.capabilities
    plain = agent_model(settings(gemini_fallback_model=None))
    assert isinstance(plain, Gemini)


# ---- FallbackLlm behaviour with scripted models ---------------------------------------------


class Scripted(BaseLlm):
    error: Exception | None = None
    fail_after_first: bool = False
    seen_models: list[str] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.seen_models.append(str(llm_request.model))
        if self.error and not self.fail_after_first:
            raise self.error
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.model)]))
        if self.error:
            raise self.error


def _collect(llm: BaseLlm) -> list[LlmResponse]:
    async def go() -> list[LlmResponse]:
        req = LlmRequest(model=llm.model)
        return [r async for r in llm.generate_content_async(req)]

    return asyncio.run(go())


def _wrap(error: Exception | None, fail_after_first: bool = False) -> FallbackLlm:
    return FallbackLlm(
        model="flash",
        primary=Scripted(
            model="flash", error=error, fail_after_first=fail_after_first, seen_models=[]
        ),
        fallback=Scripted(model="lite", seen_models=[]),
    )


def _text(rs: list[LlmResponse]) -> list[str]:
    return [r.content.parts[0].text for r in rs if r.content and r.content.parts]  # type: ignore[misc]


def test_primary_used_when_healthy() -> None:
    rs = _collect(_wrap(None))
    assert _text(rs) == ["flash"]


@pytest.mark.parametrize("code", [429, 503, 504])
def test_overload_falls_back(code: int) -> None:
    llm = _wrap(errors.APIError(code, {"error": {"message": "busy"}}))
    rs = _collect(llm)
    assert _text(rs) == ["lite"]
    assert rs[0].custom_metadata == {"fallback_model": "lite"}
    assert llm.fallback.seen_models == ["lite"]  # type: ignore[attr-defined]


def test_client_errors_are_not_retried() -> None:
    llm = _wrap(errors.APIError(400, {"error": {"message": "bad schema"}}))
    with pytest.raises(errors.APIError):
        _collect(llm)
    assert llm.fallback.seen_models == []  # type: ignore[attr-defined]


def test_no_fallback_after_partial_output() -> None:
    llm = _wrap(errors.APIError(503, {"error": {"message": "busy"}}), fail_after_first=True)
    with pytest.raises(errors.APIError):
        _collect(llm)
    assert llm.fallback.seen_models == []  # type: ignore[attr-defined]


def test_is_overload() -> None:
    assert is_overload(TimeoutError())
    assert not is_overload(ValueError())
    assert not is_overload(errors.APIError(404, {"error": {"message": "gone"}}))


def test_primary_is_skipped_during_cooldown_then_retried() -> None:
    llm = _wrap(errors.APIError(503, {"error": {"message": "busy"}}))
    assert _text(_collect(llm)) == ["lite"]
    assert _text(_collect(llm)) == ["lite"]
    assert llm.primary.seen_models == ["flash"]  # type: ignore[attr-defined]
    llm._primary_down_until = 0.0  # cooldown over
    llm.primary.error = None  # type: ignore[attr-defined]
    assert _text(_collect(llm)) == ["flash"]


def test_during_cooldown_primary_is_tried_when_fallback_is_also_busy() -> None:
    busy = errors.APIError(503, {"error": {"message": "busy"}})
    llm = FallbackLlm(
        model="flash",
        primary=Scripted(model="flash", seen_models=[]),
        fallback=Scripted(model="lite", error=busy, seen_models=[]),
    )
    llm._primary_down_until = float("inf")
    assert _text(_collect(llm)) == ["flash"]
    assert llm.fallback.seen_models == ["lite"]  # type: ignore[attr-defined]


def test_both_busy_raises_the_last_error() -> None:
    busy = errors.APIError(503, {"error": {"message": "busy"}})
    llm = FallbackLlm(
        model="flash",
        primary=Scripted(model="flash", error=busy, seen_models=[]),
        fallback=Scripted(model="lite", error=busy, seen_models=[]),
    )
    with pytest.raises(errors.APIError):
        _collect(llm)
