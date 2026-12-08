PY := .venv/bin/python
MLFLOW ?= .venv/bin/mlflow

# MODEL, VERSION, MOTIVO e CONJUNTO_NOVO vão pelo ambiente: o shell não interpreta aspas nem crase do valor.
# O próprio make expande '$' em valores da linha de comando: escreva '$$' para um '$' literal.
export MODEL VERSION MOTIVO CONJUNTO_NOVO TELAS CLASSES

.PHONY: setup data fetch build index eval app test promote rollback status mlflow-ui registrar-frescor retrain eval-explicacao portao repro restaurar testar-navegador docs docs-fetch docs-build docs-index docs-eval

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
	$(PY) -I -m zerodesperdicio.evaluation retrieval --registrar

docs-fetch:
	$(PY) -I -m zerodesperdicio.docs_pipeline fetch

docs-build:
	$(PY) -I -m zerodesperdicio.docs_pipeline build

docs-index:
	$(PY) -I -m zerodesperdicio.docs_index build

docs-eval:
	$(PY) -I -m zerodesperdicio.docs_eval --registrar

docs: docs-fetch docs-build docs-index docs-eval

app:
	.venv/bin/streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest

promote:
	$(PY) -I -m zerodesperdicio.mlops promote --model "$$MODEL" --version "$$VERSION" --motivo "$$MOTIVO" $${CONJUNTO_NOVO:+--conjunto-novo}

rollback:
	$(PY) -I -m zerodesperdicio.mlops rollback --model "$$MODEL" --version "$$VERSION" --motivo "$$MOTIVO"

status:
	$(PY) -I -m zerodesperdicio.mlops status

# Registra o último treino de visão (reports/vision_eval.json + models/freshness_classifier.joblib) como candidata.
registrar-frescor:
	$(PY) -I -m zerodesperdicio.mlops registrar-frescor

# Treina com a base do DVC (+ correções do app), registra a candidata e passa pelo portão.
# CLASSES=3 treina fresco / passando / estragado (ADR 0005). O padrão são 2 classes.
retrain:
	$(PY) -I -m zerodesperdicio.mlops retreinar $$([ "$$CLASSES" = 3 ] && echo --tres-classes)

# Precisa de ANTHROPIC_API_KEY no .env: faz 30 chamadas ao LLM.
eval-explicacao:
	$(PY) -I -m zerodesperdicio.mlops avaliar-explicacao

portao:
	$(PY) -I -m zerodesperdicio.mlops conferir-relatorios

# Máquina nova: depois de `dvc pull` e dos índices, recria as versões em produção sem retreinar.
restaurar:
	$(PY) -I -m zerodesperdicio.mlops restaurar

# Abre o app num navegador sem interface, com webcam simulada. TELAS=pasta salva as capturas.
testar-navegador:
	uv run --with playwright playwright install chromium-headless-shell
	uv run --with playwright python scripts/testar_navegador.py $${TELAS:+--telas "$$TELAS"}

repro:
	PATH="$(CURDIR)/.venv/bin:$$PATH" .venv/bin/dvc repro

# Abre o mesmo registro do CLI (segue ZD_HOME e MLFLOW_TRACKING_URI). Com servidor remoto, só mostra o endereço.
mlflow-ui:
	@uri="$$($(PY) -I -m zerodesperdicio.mlops uri)" || exit 2; \
	case "$$uri" in \
	  http*) echo "O registro é um servidor: abra $$uri no navegador." ;; \
	  *) $(MLFLOW) ui --backend-store-uri "$$uri" --port 5000 ;; \
	esac
