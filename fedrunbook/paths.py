from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CONFIG_DIR = PROJECT_ROOT / "config"

ASSETS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)
CONFIG_DIR.mkdir(exist_ok=True)

GLOBAL_MODEL_PATH = ARTIFACTS_DIR / "global_model.pt"
VOCAB_PATH = ARTIFACTS_DIR / "vocab.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
RUN_LOG_PATH = ARTIFACTS_DIR / "last_run.log"
RUN_CONFIG_PATH = ARTIFACTS_DIR / "last_run_config.json"
