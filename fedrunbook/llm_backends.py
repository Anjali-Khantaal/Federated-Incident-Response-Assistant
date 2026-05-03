from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only happens before dependencies are installed
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

SUPPORTED_BACKENDS = (
    "template",
    "dspy_ollama",
    "dspy_openai_compatible",
    "nemo_agent_toolkit",
)


@dataclass(frozen=True)
class BackendConfig:
    name: str
    lm_name: str
    api_base: Optional[str]
    api_key: Optional[str]
    model_type: Optional[str]
    temperature: float
    max_tokens: int
    requires_server: bool
    secret_env_var: Optional[str]
    notes: str


def load_project_env() -> None:
    if load_dotenv is not None:
        load_dotenv(ENV_PATH, override=False)


def get_backend_name(explicit_backend: Optional[str] = None) -> str:
    load_project_env()
    backend = (explicit_backend or os.getenv("LLM_BACKEND", "template")).strip()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend `{backend}`. Expected one of: {', '.join(SUPPORTED_BACKENDS)}"
        )
    return backend


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got `{raw}`") from exc


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got `{raw}`") from exc


def _required_env(name: str, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if value is None or value.strip() == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value.strip()


def get_backend_config(explicit_backend: Optional[str] = None) -> BackendConfig:
    backend = get_backend_name(explicit_backend)
    temperature = _float_env("DSPY_TEMPERATURE", 0.0)
    max_tokens = _int_env("DSPY_MAX_TOKENS", 700)

    if backend == "template":
        return BackendConfig(
            name=backend,
            lm_name="template",
            api_base=None,
            api_key=None,
            model_type=None,
            temperature=temperature,
            max_tokens=max_tokens,
            requires_server=False,
            secret_env_var=None,
            notes="Deterministic local answer generation; no DSPy model call is made.",
        )

    if backend == "dspy_ollama":
        model = _required_env("DSPY_OLLAMA_MODEL", "llama3.2")
        return BackendConfig(
            name=backend,
            lm_name=f"ollama_chat/{model}",
            api_base=_required_env("DSPY_OLLAMA_API_BASE", "http://localhost:11434"),
            api_key=os.getenv("DSPY_OLLAMA_API_KEY", ""),
            model_type=None,
            temperature=temperature,
            max_tokens=max_tokens,
            requires_server=True,
            secret_env_var=None,
            notes="DSPy calls a local Ollama chat model.",
        )

    if backend == "dspy_openai_compatible":
        model = _required_env("OPENAI_COMPATIBLE_MODEL", "gpt-oss-20b")
        return BackendConfig(
            name=backend,
            lm_name=f"openai/{model}",
            api_base=_required_env("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1"),
            api_key=_required_env("OPENAI_COMPATIBLE_API_KEY", "EMPTY"),
            model_type="chat",
            temperature=temperature,
            max_tokens=max_tokens,
            requires_server=True,
            secret_env_var="OPENAI_COMPATIBLE_API_KEY",
            notes="DSPy calls any OpenAI-compatible chat completions endpoint.",
        )

    model = _required_env("NEMO_MODEL_NAME", "gpt-oss-20b")
    return BackendConfig(
        name=backend,
        lm_name=f"openai/{model}",
        api_base=_required_env("NEMO_OPENAI_BASE_URL", "http://localhost:8000/v1"),
        api_key=_required_env("NEMO_OPENAI_API_KEY", "EMPTY"),
        model_type="chat",
        temperature=temperature,
        max_tokens=max_tokens,
        requires_server=True,
        secret_env_var="NEMO_OPENAI_API_KEY",
        notes=(
            "DSPy calls the OpenAI-compatible endpoint exposed by a running "
            "NeMo Agent Toolkit server."
        ),
    )


def configure_dspy_backend(backend_name: Optional[str] = None):
    import dspy

    config = get_backend_config(backend_name)
    if config.name == "template":
        raise ValueError("The template backend does not configure DSPy.")

    kwargs: Dict[str, Any] = {
        "api_base": config.api_base,
        "api_key": config.api_key,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.model_type is not None:
        kwargs["model_type"] = config.model_type

    lm = dspy.LM(config.lm_name, **kwargs)

    dspy.configure(lm=lm)
    return lm


def backend_help() -> Dict[str, Any]:
    return {
        "template": {
            "description": "No model server required. Deterministic answer generation from retrieved runbooks.",
            "required_env": ["LLM_BACKEND=template"],
            "secrets": [],
        },
        "dspy_ollama": {
            "description": "Uses DSPy with a local Ollama endpoint.",
            "required_env": ["LLM_BACKEND=dspy_ollama", "DSPY_OLLAMA_MODEL", "DSPY_OLLAMA_API_BASE"],
            "secrets": [],
        },
        "dspy_openai_compatible": {
            "description": "Uses DSPy with any OpenAI-compatible model server.",
            "required_env": [
                "LLM_BACKEND=dspy_openai_compatible",
                "OPENAI_COMPATIBLE_MODEL",
                "OPENAI_COMPATIBLE_BASE_URL",
                "OPENAI_COMPATIBLE_API_KEY",
            ],
            "secrets": ["OPENAI_COMPATIBLE_API_KEY when your endpoint requires auth"],
        },
        "nemo_agent_toolkit": {
            "description": "Uses DSPy against the NeMo Agent Toolkit OpenAI-compatible endpoint.",
            "required_env": [
                "LLM_BACKEND=nemo_agent_toolkit",
                "NEMO_MODEL_NAME",
                "NEMO_OPENAI_BASE_URL",
                "NEMO_OPENAI_API_KEY",
            ],
            "secrets": [
                "NEMO_OPENAI_API_KEY when NAT is protected",
                "NVIDIA_API_KEY only if your NAT workflow calls NVIDIA-hosted models",
            ],
        },
    }
