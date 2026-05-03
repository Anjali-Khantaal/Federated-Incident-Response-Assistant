"""Client-side Flower app for the federated runbook classifier."""

from __future__ import annotations

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedrunbook.task import create_model, evaluate_model, load_partition_data, train_model

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    hidden_dim = int(context.run_config["hidden-dim"])
    batch_size = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])

    model = create_model(hidden_dim=hidden_dim)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    partition_id = int(context.node_config["partition-id"])
    _, trainloader, _ = load_partition_data(partition_id=partition_id, batch_size=batch_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loss, train_acc = train_model(
        model=model,
        trainloader=trainloader,
        epochs=local_epochs,
        learning_rate=learning_rate,
        device=device,
    )

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(
                {
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                    "num-examples": len(trainloader.dataset),
                }
            ),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    hidden_dim = int(context.run_config["hidden-dim"])
    batch_size = int(context.run_config["batch-size"])

    model = create_model(hidden_dim=hidden_dim)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    partition_id = int(context.node_config["partition-id"])
    _, _, valloader = load_partition_data(partition_id=partition_id, batch_size=batch_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = evaluate_model(model=model, loader=valloader, device=device)

    content = RecordDict(
        {
            "metrics": MetricRecord(
                {
                    "eval_loss": float(stats.loss),
                    "eval_acc": float(stats.accuracy),
                    "num-examples": int(stats.num_examples),
                }
            )
        }
    )
    return Message(content=content, reply_to=msg)
