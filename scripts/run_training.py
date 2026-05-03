from __future__ import annotations

import argparse

from fedrunbook.service import run_federated_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Flower simulation and capture its log.")
    parser.add_argument("--num-server-rounds", type=int, default=6)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--fraction-train", type=float, default=1.0)
    parser.add_argument("--fraction-evaluate", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_federated_training(
        num_server_rounds=args.num_server_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        fraction_train=args.fraction_train,
        fraction_evaluate=args.fraction_evaluate,
    )
    print(result["combined"])
    return int(result["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
