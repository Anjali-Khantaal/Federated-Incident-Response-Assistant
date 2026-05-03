from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

from fedrunbook.demo_data import CLIENTS, INTENT_META, get_client_display_name, sample_questions
from fedrunbook.llm_backends import configure_dspy_backend, get_backend_name
from fedrunbook.paths import ARTIFACTS_DIR, GLOBAL_MODEL_PATH, METRICS_PATH, PROJECT_ROOT, RUN_LOG_PATH
from fedrunbook.retrieval import get_retriever
from fedrunbook.task import (
    INDEX_TO_LABEL,
    create_model,
    evaluate_model,
    load_client_eval_loader,
    predict_intent,
)


def load_metrics() -> List[Dict]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return []


def _load_model(hidden_dim: int = 64) -> torch.nn.Module:
    model = create_model(hidden_dim=hidden_dim)
    if GLOBAL_MODEL_PATH.exists():
        state_dict = torch.load(GLOBAL_MODEL_PATH, map_location="cpu")
        model.load_state_dict(state_dict)
    return model


def classify_question(question: str, hidden_dim: int = 64) -> Dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _load_model(hidden_dim=hidden_dim)
    probabilities = predict_intent(model=model, text=question, device=device)
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    label, confidence = ranked[0]
    return {
        "label": label,
        "confidence": confidence,
        "probabilities": ranked,
    }


def _context_from_docs(docs: List[Dict]) -> str:
    chunks = []
    for doc in docs:
        chunks.append(f"# {doc['title']}\n{doc['content']}")
    return "\n\n".join(chunks)


def _extract_action_lines(docs: List[Dict]) -> List[str]:
    lines: List[str] = []
    for doc in docs:
        for raw_line in doc["content"].splitlines():
            cleaned = raw_line.strip()
            if cleaned.startswith(("1.", "2.", "3.", "-", "Actions:")):
                lines.append(cleaned)
    unique = []
    seen = set()
    for line in lines:
        if line not in seen:
            unique.append(line)
            seen.add(line)
    return unique[:6]


def template_answer(
    *,
    client_id: str,
    predicted_intent: str,
    question: str,
    docs: List[Dict],
) -> str:
    display_name = get_client_display_name(client_id)
    team = INTENT_META[predicted_intent]["team"]
    intent_name = INTENT_META[predicted_intent]["display_name"]
    action_lines = _extract_action_lines(docs)
    bullets = "\n".join(f"- {line.lstrip('- ').strip()}" for line in action_lines[:4])
    sources = ", ".join(doc["title"] for doc in docs)
    return (
        f"**Detected intent:** {intent_name}\n\n"
        f"For **{display_name}**, the closest local runbooks suggest starting with:\n"
        f"{bullets or '- Review the top retrieved runbook and follow its recovery steps.'}\n\n"
        f"**Escalate to:** {team} if the first pass does not restore service.\n\n"
        f"**Why this answer:** It was assembled from the retrieved local documents: {sources}.\n\n"
        f"**Original question:** {question}"
    )


def answer_question(
    *,
    client_id: str,
    question: str,
    backend: Optional[str] = None,
    top_k: int = 3,
) -> Dict:
    classifier = classify_question(question)
    predicted_intent = classifier["label"]
    docs = get_retriever(client_id).search(question, top_k=top_k)
    context = _context_from_docs(docs)
    team = INTENT_META[predicted_intent]["team"]

    chosen_backend = get_backend_name(backend)
    answer = template_answer(
        client_id=client_id,
        predicted_intent=predicted_intent,
        question=question,
        docs=docs,
    )
    backend_used = "template"

    if chosen_backend != "template":
        try:
            configure_dspy_backend(chosen_backend)
            from fedrunbook.dspy_pipeline import IncidentResponseProgram
            program = IncidentResponseProgram()
            answer = program(
                client_name=get_client_display_name(client_id),
                predicted_intent=INTENT_META[predicted_intent]["display_name"],
                escalation_team=team,
                retrieved_context=context,
                question=question,
            ).answer
            backend_used = chosen_backend
        except Exception as exc:  # pragma: no cover - graceful fallback for local demos
            answer = (
                template_answer(
                    client_id=client_id,
                    predicted_intent=predicted_intent,
                    question=question,
                    docs=docs,
                )
                + f"\n\n_Backend fallback_: {chosen_backend} was requested but failed with `{exc}`."
            )
            backend_used = "template"

    return {
        "client_id": client_id,
        "client_name": get_client_display_name(client_id),
        "predicted_intent": predicted_intent,
        "predicted_intent_display": INTENT_META[predicted_intent]["display_name"],
        "confidence": classifier["confidence"],
        "probabilities": classifier["probabilities"],
        "escalation_team": team,
        "docs": docs,
        "answer": answer,
        "backend_used": backend_used,
    }


def compute_client_metrics(hidden_dim: int = 64) -> Dict[str, Dict]:
    model = _load_model(hidden_dim=hidden_dim)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output: Dict[str, Dict] = {}
    for client_id in CLIENTS:
        loader = load_client_eval_loader(client_id, batch_size=32)
        stats = evaluate_model(model=model, loader=loader, device=device)
        output[client_id] = {
            "display_name": get_client_display_name(client_id),
            "val_accuracy": float(stats.accuracy),
            "val_loss": float(stats.loss),
            "num_examples": int(stats.num_examples),
            "sample_questions": sample_questions(client_id),
        }
    return output


def run_federated_training(
    *,
    num_server_rounds: int,
    local_epochs: int,
    learning_rate: float,
    fraction_train: float = 1.0,
    fraction_evaluate: float = 1.0,
) -> Dict:
    env = os.environ.copy()
    executable_dir = str(Path(sys.executable).parent)
    env["PATH"] = executable_dir + os.pathsep + env.get("PATH", "")
    flwr_executable = shutil.which("flwr", path=env["PATH"]) or "flwr"

    cmd = [
        flwr_executable,
        "run",
        ".",
        "local",
        "--run-config",
        (
            f"num-server-rounds={num_server_rounds} "
            f"local-epochs={local_epochs} "
            f"learning-rate={learning_rate} "
            f"fraction-train={fraction_train} "
            f"fraction-evaluate={fraction_evaluate}"
        ),
        "--federation-config",
        "num-supernodes=3 client-resources-num-cpus=1 client-resources-num-gpus=0.0",
        "--stream",
    ]
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    RUN_LOG_PATH.write_text(combined, encoding="utf-8")
    return {
        "success": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "combined": combined,
        "command": " ".join(cmd),
    }


def load_last_log() -> str:
    if RUN_LOG_PATH.exists():
        return RUN_LOG_PATH.read_text(encoding="utf-8")
    return ""


def readme_markdown_snippet() -> str:
    return (
        "![Architecture](assets/architecture.png)\n\n"
        "![Federated rounds](assets/federated_rounds.gif)\n\n"
        "![UI preview](assets/ui_mock.png)\n\n"
        "![Privacy flow](assets/privacy_flow.png)"
    )
