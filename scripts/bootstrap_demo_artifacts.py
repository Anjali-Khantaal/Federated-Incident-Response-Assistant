from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from fedrunbook.demo_data import CLIENTS
from fedrunbook.paths import ARTIFACTS_DIR, GLOBAL_MODEL_PATH, METRICS_PATH
from fedrunbook.task import create_model, evaluate_model, load_global_test_loader, load_partition_data, train_model


def average_state_dicts(weighted_states):
    total_weight = sum(weight for _, weight in weighted_states)
    avg_state = deepcopy(weighted_states[0][0])
    for key in avg_state:
        avg_state[key] = sum(state[key] * (weight / total_weight) for state, weight in weighted_states)
    return avg_state


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    hidden_dim = 64
    batch_size = 16
    local_epochs = 2
    lr = 0.05
    rounds = 6

    global_model = create_model(hidden_dim=hidden_dim)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    metrics = []

    for round_idx in range(1, rounds + 1):
        weighted_states = []
        train_losses, train_accs, eval_losses, eval_accs = [], [], [], []

        for partition_id, _ in enumerate(CLIENTS):
            local_model = create_model(hidden_dim=hidden_dim)
            local_model.load_state_dict(global_model.state_dict())

            _, trainloader, valloader = load_partition_data(partition_id=partition_id, batch_size=batch_size)
            train_loss, train_acc = train_model(
                model=local_model,
                trainloader=trainloader,
                epochs=local_epochs,
                learning_rate=lr,
                device=device,
            )
            eval_stats = evaluate_model(local_model, valloader, device)

            weighted_states.append((deepcopy(local_model.state_dict()), len(trainloader.dataset)))
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            eval_losses.append(eval_stats.loss)
            eval_accs.append(eval_stats.accuracy)

        global_model.load_state_dict(average_state_dicts(weighted_states))
        server_stats = evaluate_model(global_model, load_global_test_loader(batch_size=32), device)

        metrics.append(
            {
                "round": round_idx,
                "train_metrics": {
                    "train_loss": float(sum(train_losses) / len(train_losses)),
                    "train_acc": float(sum(train_accs) / len(train_accs)),
                    "num-examples": float(sum(weight for _, weight in weighted_states)),
                },
                "client_eval_metrics": {
                    "eval_loss": float(sum(eval_losses) / len(eval_losses)),
                    "eval_acc": float(sum(eval_accs) / len(eval_accs)),
                    "num-examples": float(len(CLIENTS) * 7),
                },
                "server_eval_metrics": {
                    "accuracy": float(server_stats.accuracy),
                    "loss": float(server_stats.loss),
                },
                "learning_rate": lr,
            }
        )

    torch.save(global_model.state_dict(), GLOBAL_MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "summary.json").write_text(
        json.dumps(
            {
                "num_rounds": rounds,
                "bootstrap": True,
                "final_server_metrics": metrics[-1]["server_eval_metrics"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "last_run_config.json").write_text(
        json.dumps(
            {
                "num-server-rounds": rounds,
                "local-epochs": local_epochs,
                "learning-rate": lr,
                "hidden-dim": hidden_dim,
                "batch-size": batch_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "last_run.log").write_text(
        "Bootstrap artifacts generated without Flower so the UI has something to show immediately.\n"
        "Run `flwr run . --stream` to replace them with a real Flower execution log.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
