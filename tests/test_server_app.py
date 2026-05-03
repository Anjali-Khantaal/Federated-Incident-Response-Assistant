from flwr.app import ArrayRecord

from fedrunbook.server_app import build_global_evaluate_fn
from fedrunbook.task import create_model


def test_global_evaluate_fn_respects_hidden_dim():
    model = create_model(hidden_dim=8)
    arrays = ArrayRecord(model.state_dict())
    evaluate = build_global_evaluate_fn(hidden_dim=8, batch_size=8)

    metrics = evaluate(0, arrays)

    assert 0 <= float(metrics["accuracy"]) <= 1
    assert float(metrics["loss"]) >= 0
