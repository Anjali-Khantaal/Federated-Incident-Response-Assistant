PYTHON ?= python3
VENV ?= .venv
NEMO_VENV ?= .venv-nemo
VENV_PYTHON := $(VENV)/bin/python
NEMO_PYTHON := $(NEMO_VENV)/bin/python

venv:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install -U pip
	$(VENV_PYTHON) -m pip install -e ".[dev]"

install:
	python -m pip install -e .

install-dev:
	python -m pip install -e ".[dev]"

nemo-venv:
	$(PYTHON) -m venv $(NEMO_VENV)
	$(NEMO_PYTHON) -m pip install -U pip
	$(NEMO_PYTHON) -m pip install -r requirements-nemo.txt

nemo-validate:
	NAT_CONFIG_DIR=.nat $(NEMO_VENV)/bin/nat validate --config_file config/nemo_agent_toolkit_reference.yml

nemo-serve:
	NAT_CONFIG_DIR=.nat $(NEMO_VENV)/bin/nat serve --config_file config/nemo_agent_toolkit_reference.yml

test:
	$(VENV_PYTHON) -m pytest

train:
	$(VENV_PYTHON) scripts/run_training.py

app:
	PATH="$(VENV)/bin:$$PATH" $(VENV)/bin/streamlit run app.py

check-backends:
	$(VENV_PYTHON) scripts/check_llm_backends.py --backend all

assets:
	$(VENV_PYTHON) scripts/generate_readme_assets.py

bootstrap:
	$(VENV_PYTHON) scripts/bootstrap_demo_artifacts.py

clean:
	rm -f artifacts/*.pt artifacts/*.json artifacts/*.log
