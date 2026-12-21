import pytest

from common.config import Settings


def test_defaults_point_to_local_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRIAGE_MODEL", raising=False)
    s = Settings(_env_file=None)
    assert s.embedding_dim == 384
    assert s.triage_model.startswith("gemini/")
    assert s.max_tool_calls == 6


def test_env_overrides_triage_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_MODEL", "openai/complaint-triage")
    monkeypatch.setenv("TRIAGE_API_BASE", "http://localhost:8080/v1")
    s = Settings(_env_file=None)
    assert s.triage_model == "openai/complaint-triage"
    assert s.triage_api_base == "http://localhost:8080/v1"


def test_api_key_is_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "abc123")
    s = Settings(_env_file=None)
    assert s.google_api_key is not None
    assert "abc123" not in repr(s)
