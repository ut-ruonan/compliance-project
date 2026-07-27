.PHONY: setup lint test cov eda ledgar baseline train api ui clean

VENV ?= .venv
PY   := $(VENV)/bin/python
PIP  := $(VENV)/bin/pip

setup:                     ## 建虚拟环境并以可编辑模式安装本项目
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@echo "✅ 完成。之后按阶段追加：make setup-ml / setup-rag / setup-api"

setup-data:
	$(PIP) install -e ".[data,dev]"

setup-ml:
	$(PIP) install -e ".[ml,data,dev]"

setup-torch:
	$(PIP) install -e ".[torch,ml,data,dev]"

setup-rag:
	$(PIP) install -e ".[rag,dev]"

setup-api:
	$(PIP) install -e ".[api,dev]"

lint:
	$(VENV)/bin/ruff check src tests

test:
	$(VENV)/bin/pytest

cov:
	$(VENV)/bin/pytest --cov --cov-report=term-missing

eda:
	$(PY) scripts/eda_leakage.py

baseline:
	$(PY) scripts/day3_baseline.py

ledgar:
	$(PY) -c "from compliance.ingestion.datasets import download_ledgar; download_ledgar()"

api:
	$(VENV)/bin/uvicorn compliance.api.app:app --reload --port 8000

ui:
	$(VENV)/bin/streamlit run src/compliance/api/ui.py

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .coverage
