# App do ZeroDesperdício. Os dados (data/), o registro (mlruns/) e os relatórios ficam fora da imagem
# e entram por volume (docker-compose.yml). A chave do LLM, se houver, entra pelo .env em tempo de execução.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
# libgl1 e libglib2.0-0: exigidas pelo opencv do OCR (RapidOCR); sem elas o app segue sem OCR e não avisa.
RUN apt-get update && apt-get install -y --no-install-recommends make git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependências primeiro (camada reaproveitada enquanto o uv.lock não muda)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
RUN uv sync --frozen --no-dev

EXPOSE 8501
CMD [".venv/bin/streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
