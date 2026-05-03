from __future__ import annotations

import json
import time
from logging import INFO
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
from flwr.serverapp.strategy.strategy_utils import log_strategy_start_info


def metric_record_to_dict(metric_record: Optional[MetricRecord]) -> Dict[str, float]:
    if metric_record is None:
        return {}
    clean: Dict[str, float] = {}
    for key, value in dict(metric_record).items():
        if isinstance(value, (int, float)):
            clean[key] = float(value)
    return clean


class LoggingFedAvg(FedAvg):
    """FedAvg with lightweight metric logging and artifact export."""

    def set_artifact_dir(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        config["current_round"] = int(server_round)
        return super().configure_train(server_round, arrays, config, grid)

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        config["current_round"] = int(server_round)
        return super().configure_evaluate(server_round, arrays, config, grid)

    def _save_metrics(self, metrics_path: Path, snapshots: list[dict]) -> None:
        metrics_path.write_text(json.dumps(snapshots, indent=2), encoding="utf-8")

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Result:
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)

        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config

        result = Result()
        arrays = initial_arrays
        round_snapshots: list[dict] = []
        start_time = time.time()

        if evaluate_fn is not None:
            initial_eval = evaluate_fn(0, arrays)
            if initial_eval is not None:
                result.evaluate_metrics_serverapp[0] = initial_eval

        for current_round in range(1, num_rounds + 1):
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            train_replies = grid.send_and_receive(
                messages=self.configure_train(current_round, arrays, train_config, grid),
                timeout=timeout,
            )
            agg_arrays, agg_train_metrics = self.aggregate_train(current_round, train_replies)
            if agg_arrays is not None:
                arrays = agg_arrays
                result.arrays = agg_arrays
            if agg_train_metrics is not None:
                result.train_metrics_clientapp[current_round] = agg_train_metrics

            eval_replies = grid.send_and_receive(
                messages=self.configure_evaluate(current_round, arrays, evaluate_config, grid),
                timeout=timeout,
            )
            agg_eval_metrics = self.aggregate_evaluate(current_round, eval_replies)
            if agg_eval_metrics is not None:
                result.evaluate_metrics_clientapp[current_round] = agg_eval_metrics

            server_eval = evaluate_fn(current_round, arrays) if evaluate_fn is not None else None
            if server_eval is not None:
                result.evaluate_metrics_serverapp[current_round] = server_eval

            round_snapshots.append(
                {
                    "round": current_round,
                    "train_metrics": metric_record_to_dict(agg_train_metrics),
                    "client_eval_metrics": metric_record_to_dict(agg_eval_metrics),
                    "server_eval_metrics": metric_record_to_dict(server_eval),
                    "learning_rate": float(train_config.get("lr", 0.0)),
                }
            )

        metrics_path = self.artifact_dir / "metrics.json"
        self._save_metrics(metrics_path, round_snapshots)

        torch.save(arrays.to_torch_state_dict(), self.artifact_dir / "global_model.pt")

        summary = {
            "num_rounds": num_rounds,
            "duration_seconds": round(time.time() - start_time, 3),
            "final_server_metrics": metric_record_to_dict(result.evaluate_metrics_serverapp.get(num_rounds)),
        }
        (self.artifact_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return result
