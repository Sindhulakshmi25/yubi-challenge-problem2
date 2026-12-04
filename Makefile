PYTHON ?= $(shell command -v python3 || command -v python)
VENV := .venv

.PHONY: run test docker

$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --no-cache-dir -r requirements.txt
	touch $(VENV)/.installed

run: $(VENV)/.installed
	$(VENV)/bin/python -m src.cli --full

test: $(VENV)/.installed
	$(VENV)/bin/python -m pytest -q

docker:
	docker build -t yubi-bond-valuation .
	docker run --rm -v "$$(pwd)/outputs:/app/outputs" yubi-bond-valuation