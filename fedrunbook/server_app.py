"""Server-side Flower app for the federated runbook classifier."""

from __future__ import annotations

import json
from typing import Callable

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from fedrunbook.paths import ARTIFACTS_DIR, RUN_CONFIG_PATH
from fedrunbook.strategy import LoggingFedAvg
from fedrunbook.task import create_model, evaluate_model, get_vocab, load_global_test_loader

app = ServerApp()


def build_global_evaluate_fn(
    *, hidden_dim: int, batch_size: int
) -> Callable[[int, ArrayRecord], MetricRecord]:
    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = create_model(hidden_dim=hidden_dim)
        model.load_state_dict(arrays.to_torch_state_dict())
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        testloader = load_global_test_loader(batch_size=batch_size)
        stats = evaluate_model(model=model, loader=testloader, device=device)
        return MetricRecord({"accuracy": float(stats.accuracy), "loss": float(stats.loss)})

    return evaluate


global_evaluate = build_global_evaluate_fn(hidden_dim=64, batch_size=32)


@app.main()
def main(grid: Grid, context: Context) -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    get_vocab()  # Ensure the shared vocabulary exists before clients start.

    run_config = {
        "num-server-rounds": int(context.run_config["num-server-rounds"]),
        "fraction-train": float(context.run_config["fraction-train"]),
        "fraction-evaluate": float(context.run_config["fraction-evaluate"]),
        "local-epochs": int(context.run_config["local-epochs"]),
        "learning-rate": float(context.run_config["learning-rate"]),
        "batch-size": int(context.run_config["batch-size"]),
        "hidden-dim": int(context.run_config["hidden-dim"]),
    }
    RUN_CONFIG_PATH.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    model = create_model(hidden_dim=run_config["hidden-dim"])
    arrays = ArrayRecord(model.state_dict())

    strategy = LoggingFedAvg(
        fraction_train=run_config["fraction-train"],
        fraction_evaluate=run_config["fraction-evaluate"],
    )
    strategy.set_artifact_dir(ARTIFACTS_DIR)

    strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": run_config["learning-rate"]}),
        num_rounds=run_config["num-server-rounds"],
        evaluate_fn=build_global_evaluate_fn(
            hidden_dim=run_config["hidden-dim"],
            batch_size=run_config["batch-size"],
        ),
    )
