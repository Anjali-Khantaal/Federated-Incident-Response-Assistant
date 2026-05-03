import os
import sys
from pathlib import Path

from fedrunbook.demo_data import get_client_docs
from fedrunbook.service import run_federated_training, template_answer


def test_template_answer_includes_client_sources_and_escalation():
    docs = get_client_docs("detector_ops")[:2]

    answer = template_answer(
        client_id="detector_ops",
        predicted_intent="restart",
        question="How do I restart event-builder safely?",
        docs=docs,
    )

    assert "Detector Ops" in answer
    assert "Platform Operations" in answer
    assert docs[0]["title"] in answer


def test_run_federated_training_exposes_venv_bin_to_flower_helpers(monkeypatch, tmp_path):
    calls = {}

    class FakeProcess:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("fedrunbook.service.RUN_LOG_PATH", tmp_path / "last_run.log")
    monkeypatch.setattr("fedrunbook.service.subprocess.run", fake_run)

    result = run_federated_training(
        num_server_rounds=1,
        local_epochs=1,
        learning_rate=0.05,
    )

    assert result["success"] is True
    assert calls["cmd"][1:3] == ["run", "."]
    assert calls["cmd"][3] == "local"
    assert "--federation-config" in calls["cmd"]
    first_path_entry = calls["kwargs"]["env"]["PATH"].split(os.pathsep)[0]
    assert Path(first_path_entry) == Path(sys.executable).parent
