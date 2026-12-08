"""Docker: o app e a interface do MLflow sobem com os dados e o registro montados de fora."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]


def test_dockerfile_installs_with_uv_lock_and_runs_streamlit():
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen" in df  # instala exatamente o uv.lock
    assert "streamlit" in df and "0.0.0.0" in df and "8501" in df
    assert "ANTHROPIC_API_KEY" not in df  # chave nunca vai para a imagem


def test_dockerignore_keeps_data_and_secrets_out():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for p in (".env", ".venv", "data", "mlruns", ".git", ".superpowers", ".dvc", "datasets"):
        assert p in ignored, p


def test_compose_app_and_mlflow_share_the_registry():
    s = _compose()
    assert set(s) == {"app", "mlflow"}
    assert "8501:8501" in s["app"]["ports"] and "5000:5000" in s["mlflow"]["ports"]
    for name in ("app", "mlflow"):
        vols = s[name]["volumes"]
        # registro montado no MESMO caminho do host: os artefatos gravados fora do container continuam válidos
        assert "${PWD}/mlruns:${PWD}/mlruns" in vols, name
        assert s[name]["environment"]["MLFLOW_TRACKING_URI"] == "sqlite:///${PWD}/mlruns/mlflow.db"
    assert "./data:/app/data" in s["app"]["volumes"]
    assert "--backend-store-uri" in " ".join(s["mlflow"]["command"])


def test_imagem_tem_as_bibliotecas_que_o_ocr_precisa():
    # o RapidOCR usa opencv-python, que na imagem slim falha com "libxcb.so.1: cannot open shared object file"
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "libgl1" in df and "libglib2.0-0" in df
