from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fedrunbook.llm_backends import SUPPORTED_BACKENDS, configure_dspy_backend, get_backend_config


def _mask(value: str | None) -> str:
    if value is None:
        return ""
    if value in {"", "EMPTY"}:
        return value
    if len(value) <= 6:
        return "***"
    return f"{value[:3]}...{value[-3:]}"


def _selected_backends(name: str) -> Iterable[str]:
    if name == "all":
        return SUPPORTED_BACKENDS
    return [name]


def check_backend(name: str, *, live: bool) -> None:
    config = get_backend_config(name)
    print(f"[ok] {name}")
    print(f"     lm_name={config.lm_name}")
    if config.api_base:
        print(f"     api_base={config.api_base}")
    if config.secret_env_var:
        print(f"     {config.secret_env_var}={_mask(config.api_key)}")
    print(f"     notes={config.notes}")

    if live and config.name != "template":
        lm = configure_dspy_backend(config.name)
        response = lm("Reply with exactly: backend ready")
        print(f"     live_response={response}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate DSPy and NeMo backend environment wiring.")
    parser.add_argument(
        "--backend",
        choices=[*SUPPORTED_BACKENDS, "all"],
        default="all",
        help="Backend to validate. Defaults to all configured backends.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Actually call configured model servers. Offline validation is the default.",
    )
    args = parser.parse_args()

    for backend in _selected_backends(args.backend):
        check_backend(backend, live=args.live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
