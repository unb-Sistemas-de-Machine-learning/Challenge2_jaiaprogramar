PY := .venv/bin/python

.PHONY: setup data fetch build index eval app test docs docs-fetch docs-build docs-index docs-eval

setup:
	uv sync --extra dev

fetch:
	$(PY) -I -m zerodesperdicio.pipeline fetch

build:
	$(PY) -I -m zerodesperdicio.pipeline build

data: fetch build

index:
	$(PY) -I -m zerodesperdicio.index build

eval:
	$(PY) -I -m zerodesperdicio.evaluation retrieval

docs-fetch:
	$(PY) -I -m zerodesperdicio.docs_pipeline fetch

docs-build:
	$(PY) -I -m zerodesperdicio.docs_pipeline build

docs-index:
	$(PY) -I -m zerodesperdicio.docs_index build

docs-eval:
	$(PY) -I -m zerodesperdicio.docs_eval

docs: docs-fetch docs-build docs-index docs-eval

app:
	.venv/bin/streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest
