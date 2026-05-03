import torch

from fedrunbook.task import (
    create_model,
    evaluate_model,
    load_partition_data,
    tokenize,
    train_model,
    vectorize_text,
)


def test_tokenize_and_vectorize_text_counts_known_tokens():
    vocab = {"readout-gateway": 0, "vpn": 1}

    vector = vectorize_text("VPN vpn readout-gateway unknown", vocab)

    assert tokenize("VPN / route-check") == ["vpn", "/", "route-check"]
    assert vector.tolist() == [1.0, 2.0]


def test_small_cpu_training_pass_returns_valid_metrics():
    _, trainloader, valloader = load_partition_data(partition_id=0, batch_size=16)
    model = create_model(hidden_dim=8)
    device = torch.device("cpu")

    train_loss, train_acc = train_model(
        model=model,
        trainloader=trainloader,
        epochs=1,
        learning_rate=0.01,
        device=device,
    )
    stats = evaluate_model(model=model, loader=valloader, device=device)

    assert train_loss >= 0
    assert 0 <= train_acc <= 1
    assert stats.loss >= 0
    assert 0 <= stats.accuracy <= 1
    assert stats.num_examples == len(valloader.dataset)
