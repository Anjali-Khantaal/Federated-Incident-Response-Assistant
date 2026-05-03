import sys
import types

import pytest

from fedrunbook.llm_backends import configure_dspy_backend, get_backend_config, get_backend_name


def _fake_dspy(monkeypatch):
    calls = {}
    fake = types.SimpleNamespace()

    def lm(name, **kwargs):
        calls["lm"] = {"name": name, "kwargs": kwargs}
        return {"name": name, "kwargs": kwargs}

    def configure(**kwargs):
        calls["configure"] = kwargs

    fake.LM = lm
    fake.configure = configure
    monkeypatch.setitem(sys.modules, "dspy", fake)
    return calls


def test_get_backend_name_validates_supported_values(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "template")
    assert get_backend_name() == "template"

    monkeypatch.setenv("LLM_BACKEND", "bad_backend")
    with pytest.raises(ValueError, match="Unsupported backend"):
        get_backend_name()


def test_template_backend_needs_no_model_server():
    config = get_backend_config("template")

    assert config.name == "template"
    assert config.requires_server is False
    assert config.api_base is None


def test_configure_dspy_ollama_uses_ollama_chat_provider(monkeypatch):
    calls = _fake_dspy(monkeypatch)
    monkeypatch.setenv("DSPY_OLLAMA_MODEL", "llama3.2")
    monkeypatch.setenv("DSPY_OLLAMA_API_BASE", "http://localhost:11434")
    monkeypatch.setenv("DSPY_TEMPERATURE", "0.0")
    monkeypatch.setenv("DSPY_MAX_TOKENS", "300")

    configure_dspy_backend("dspy_ollama")

    assert calls["lm"]["name"] == "ollama_chat/llama3.2"
    assert calls["lm"]["kwargs"]["api_base"] == "http://localhost:11434"
    assert calls["lm"]["kwargs"]["api_key"] == ""
    assert calls["lm"]["kwargs"]["max_tokens"] == 300


def test_configure_nemo_uses_openai_compatible_endpoint(monkeypatch):
    calls = _fake_dspy(monkeypatch)
    monkeypatch.setenv("NEMO_MODEL_NAME", "nemo-local-model")
    monkeypatch.setenv("NEMO_OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("NEMO_OPENAI_API_KEY", "EMPTY")

    configure_dspy_backend("nemo_agent_toolkit")

    assert calls["lm"]["name"] == "openai/nemo-local-model"
    assert calls["lm"]["kwargs"]["api_base"] == "http://localhost:8000/v1"
    assert calls["lm"]["kwargs"]["api_key"] == "EMPTY"
    assert calls["lm"]["kwargs"]["model_type"] == "chat"
    assert calls["configure"]["lm"]["name"] == "openai/nemo-local-model"
