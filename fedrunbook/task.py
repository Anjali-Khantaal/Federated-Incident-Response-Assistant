from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from fedrunbook.demo_data import CLIENTS, INTENT_META, build_ticket_corpus, get_client_docs
from fedrunbook.paths import VOCAB_PATH

INTENT_ORDER = list(INTENT_META.keys())
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(INTENT_ORDER)}
INDEX_TO_LABEL = {idx: label for label, idx in LABEL_TO_INDEX.items()}
CLIENT_ORDER = list(CLIENTS.keys())


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_/-]+", text.lower())


def _split_rows(rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    total = len(rows)
    train_end = int(total * 0.7)
    val_end = int(total * 0.85)
    return {
        "train": rows[:train_end],
        "val": rows[train_end:val_end],
        "test": rows[val_end:],
    }


def build_partitioned_corpus(seed: int = 11) -> Dict[str, Dict[str, List[Dict[str, str]]]]:
    random.seed(seed)
    raw = build_ticket_corpus(seed=seed)
    return {client_id: _split_rows(rows) for client_id, rows in raw.items()}


_CORPUS_CACHE = build_partitioned_corpus()


def get_corpus() -> Dict[str, Dict[str, List[Dict[str, str]]]]:
    return _CORPUS_CACHE


def build_vocab(min_freq: int = 1) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for client_id, splits in get_corpus().items():
        for row in splits["train"]:
            counter.update(tokenize(row["text"]))
        for doc in get_client_docs(client_id):
            counter.update(tokenize(doc["title"]))
            counter.update(tokenize(doc["content"]))
    ordered_tokens = sorted(token for token, freq in counter.items() if freq >= min_freq)
    return {token: idx for idx, token in enumerate(ordered_tokens)}


def get_vocab() -> Dict[str, int]:
    if VOCAB_PATH.exists():
        return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocab = build_vocab()
    VOCAB_PATH.write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    return vocab


def vectorize_text(text: str, vocab: Dict[str, int]) -> torch.Tensor:
    vector = torch.zeros(len(vocab), dtype=torch.float32)
    for token in tokenize(text):
        idx = vocab.get(token)
        if idx is not None:
            vector[idx] += 1.0
    return vector


class TicketDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], vocab: Dict[str, int]) -> None:
        self.features = [vectorize_text(row["text"], vocab) for row in rows]
        self.labels = [LABEL_TO_INDEX[row["label"]] for row in rows]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


class SimpleTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def create_model(hidden_dim: int = 64) -> SimpleTextClassifier:
    vocab = get_vocab()
    return SimpleTextClassifier(
        vocab_size=len(vocab),
        hidden_dim=hidden_dim,
        num_classes=len(INTENT_ORDER),
    )


@dataclass
class EvalStats:
    loss: float
    accuracy: float
    num_examples: int


def _make_loader(rows: List[Dict[str, str]], vocab: Dict[str, int], batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TicketDataset(rows, vocab)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def partition_id_to_client_id(partition_id: int) -> str:
    return CLIENT_ORDER[partition_id % len(CLIENT_ORDER)]


def load_partition_data(partition_id: int, batch_size: int) -> Tuple[str, DataLoader, DataLoader]:
    client_id = partition_id_to_client_id(partition_id)
    splits = get_corpus()[client_id]
    vocab = get_vocab()
    trainloader = _make_loader(splits["train"], vocab, batch_size=batch_size, shuffle=True)
    valloader = _make_loader(splits["val"], vocab, batch_size=batch_size, shuffle=False)
    return client_id, trainloader, valloader


def load_global_test_loader(batch_size: int) -> DataLoader:
    rows: List[Dict[str, str]] = []
    for splits in get_corpus().values():
        rows.extend(splits["test"])
    return _make_loader(rows, get_vocab(), batch_size=batch_size, shuffle=False)


def load_client_eval_loader(client_id: str, batch_size: int = 32) -> DataLoader:
    rows = get_corpus()[client_id]["val"]
    return _make_loader(rows, get_vocab(), batch_size=batch_size, shuffle=False)


def train_model(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> Tuple[float, float]:
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for _ in range(epochs):
        for features, labels in trainloader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_examples += int(labels.shape[0])

    avg_loss = total_loss / max(1, epochs * len(trainloader))
    accuracy = total_correct / max(1, total_examples)
    return avg_loss, accuracy


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> EvalStats:
    criterion = nn.CrossEntropyLoss().to(device)
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            total_loss += float(criterion(logits, labels).item())
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_examples += int(labels.shape[0])

    avg_loss = total_loss / max(1, len(loader))
    accuracy = total_correct / max(1, total_examples)
    return EvalStats(loss=avg_loss, accuracy=accuracy, num_examples=total_examples)


def predict_intent(model: nn.Module, text: str, device: torch.device) -> Dict[str, float]:
    model.to(device)
    model.eval()
    vocab = get_vocab()
    tensor = vectorize_text(text, vocab).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().flatten().tolist()
    return {INDEX_TO_LABEL[idx]: float(prob) for idx, prob in enumerate(probs)}
