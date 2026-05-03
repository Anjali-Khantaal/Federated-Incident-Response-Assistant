# Federated Incident Response Assistant

Federated Incident Response Assistant is a local reference app for incident-support workflows. It trains a shared intent classifier with Flower across three simulated organizations, retrieves runbooks from the selected client's local corpus, and generates an operator-facing answer through a configurable answer backend.

The core idea is simple: improve the shared classifier without moving raw tickets or runbooks out of each client boundary.

## What It Does

- Trains a PyTorch intent classifier with Flower FedAvg across 3 simulated clients.
- Keeps each client's support tickets and runbooks local to that client.
- Retrieves relevant runbook snippets with client-local TF-IDF search.
- Generates answers through one selected backend: `template`, `dspy_ollama`, `dspy_openai_compatible`, or `nemo_agent_toolkit`.
- Shows the full workflow in Streamlit: training metrics, client data, chat answers, retrieved sources, and logs.
- Writes reproducible outputs to `artifacts/` and includes tests for the training, retrieval, backend, and UI service paths.

## System Flow

![Architecture](assets/architecture.png)

![Federated rounds](assets/federated_rounds.gif)

![Privacy flow](assets/privacy_flow.png)

## Application Screenshots

### Overview

![Overview screenshot](assets/screenshots/01_overview.png)

### Training Dashboard

![Training Dashboard screenshot](assets/screenshots/02_training_dashboard.png)

### Client Explorer

![Client Explorer screenshot](assets/screenshots/03_client_explorer.png)

### Chat Demo with DSPy + Ollama

![Chat Demo DSPy Ollama screenshot](assets/screenshots/04_chat_demo_dspy_ollama.png)

## Quickstart

Run these commands from the repository root.

```bash
make venv
source .venv/bin/activate
cp .env.example .env
make check-backends
make test
make train
make app
```

Open the Streamlit URL printed by `make app`, usually:

```text
http://localhost:8501
```

The repo ships with starter artifacts, so you can launch the app before training. Running `make train` replaces those starter files with a real Flower simulation run.

## Asking Questions

Open the **Chat Demo** tab in Streamlit.

1. Choose **Route question as client**.
2. Choose **Answer backend**.
3. Enter an operations question.
4. Click **Generate answer**.

Useful examples:

```text
How do I recover when the main service is unhealthy and jobs are not moving?
I cannot log in to the portal; my proxy may have expired.
The archive queue backlog keeps rising after last night's run.
Where is the runbook for restarting the gateway after heartbeats stop?
```

Each answer shows the predicted intent, confidence, escalation team, backend used, probability chart, and retrieved client-local documents.

## Backend Modes

The classifier and retrieval steps always run locally. `LLM_BACKEND` only changes the answer-generation layer.

| Backend | Use When | Required Configuration |
| --- | --- | --- |
| `template` | You want a no-secrets local demo. | `LLM_BACKEND=template` |
| `dspy_ollama` | You have a local Ollama model. | `DSPY_OLLAMA_MODEL`, `DSPY_OLLAMA_API_BASE` |
| `dspy_openai_compatible` | You have any OpenAI-compatible chat completions server. | `OPENAI_COMPATIBLE_MODEL`, `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_API_KEY` |
| `nemo_agent_toolkit` | You want DSPy to call a NeMo Agent Toolkit OpenAI-compatible endpoint. | `NEMO_MODEL_NAME`, `NEMO_OPENAI_BASE_URL`, `NEMO_OPENAI_API_KEY` |

### DSPy + Ollama

Use the exact model tag installed in Ollama.

```bash
ollama list
ollama run llama3.2:3b
```

Set:

```bash
LLM_BACKEND=dspy_ollama
DSPY_OLLAMA_MODEL=llama3.2:3b
DSPY_OLLAMA_API_BASE=http://localhost:11434
```

Validate the live path:

```bash
python scripts/check_llm_backends.py --backend dspy_ollama --live
```

### DSPy + OpenAI-Compatible Server

Set:

```bash
LLM_BACKEND=dspy_openai_compatible
OPENAI_COMPATIBLE_BASE_URL=http://localhost:8000/v1
OPENAI_COMPATIBLE_MODEL=gpt-oss-20b
OPENAI_COMPATIBLE_API_KEY=EMPTY
```

Use `EMPTY` only for local servers that do not require authentication. For hosted or protected endpoints, replace it with the real API key.

### DSPy + NeMo Agent Toolkit

NeMo Agent Toolkit runs in a separate environment because its dependency constraints conflict with Flower's current `rich` requirement.

```bash
make nemo-venv
make nemo-validate
make nemo-serve
```

Set:

```bash
LLM_BACKEND=nemo_agent_toolkit
NEMO_OPENAI_BASE_URL=http://localhost:8000/v1
NEMO_MODEL_NAME=gpt-oss-20b
NEMO_OPENAI_API_KEY=EMPTY
```

In this mode the request path is:

```text
App -> DSPy -> NeMo Agent Toolkit -> upstream model
```

The reference config is [config/nemo_agent_toolkit_reference.yml](config/nemo_agent_toolkit_reference.yml). It serves an OpenAI-compatible endpoint on port `8000` and forwards to an upstream model server at `http://localhost:9000/v1` by default.

## Outputs and Logs

| Output | Location |
| --- | --- |
| Global model checkpoint | `artifacts/global_model.pt` |
| Per-round training and evaluation metrics | `artifacts/metrics.json` |
| Latest training summary | `artifacts/summary.json` |
| Last Flower run config | `artifacts/last_run_config.json` |
| Captured Flower log | `artifacts/last_run.log` |
| Streamlit logs | Terminal running `make app` |

The app does not persist per-question traces. The Chat Demo shows the relevant trace state inline: selected client, backend used, predicted intent, confidence, probability distribution, retrieved documents, and generated answer. If an LLM backend fails, the app falls back to `template` and includes the failure reason in the answer.

## Project Layout

```text
repo-root/
├── app.py                         # Streamlit UI
├── artifacts/                     # checkpoints, metrics, summaries, logs
├── assets/                        # diagrams and captured screenshots
├── config/                        # NeMo Agent Toolkit reference config
├── fedrunbook/
│   ├── client_app.py              # Flower ClientApp
│   ├── server_app.py              # Flower ServerApp
│   ├── strategy.py                # FedAvg strategy and artifact export
│   ├── task.py                    # model, data loaders, train/eval
│   ├── retrieval.py               # client-local TF-IDF retrieval
│   ├── dspy_pipeline.py           # DSPy answer signature/program
│   ├── llm_backends.py            # backend selection and DSPy config
│   └── service.py                 # app-facing service functions
├── scripts/
│   ├── check_llm_backends.py
│   ├── capture_readme_screenshots.py
│   ├── generate_readme_assets.py
│   └── run_training.py
├── tests/
└── pyproject.toml
```

## Refreshing README Assets

Regenerate static diagrams:

```bash
python scripts/generate_readme_assets.py
```

Refresh Streamlit screenshots after starting the app:

```bash
make app
python scripts/capture_readme_screenshots.py
```

If Streamlit is running on another port:

```bash
STREAMLIT_URL=http://localhost:8502 python scripts/capture_readme_screenshots.py
```

## Verification

```bash
make test
make check-backends
```

`make check-backends` validates backend configuration without making live model calls. Add `--live` to `scripts/check_llm_backends.py` when the target model server is running.
