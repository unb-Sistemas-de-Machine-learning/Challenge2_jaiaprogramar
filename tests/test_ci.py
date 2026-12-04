"""O workflow do GitHub Actions roda a suíte a cada PR e confere o portão (mlops/gates.yaml)."""
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


def _load():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML lê a chave `on:` como True
    return data, data.get("on", data.get(True))


def test_ci_runs_on_pull_requests_and_main():
    _, on = _load()
    assert "pull_request" in on
    assert "main" in on["push"]["branches"]


def test_ci_installs_with_uv_and_runs_pytest_and_gates():
    data, _ = _load()
    steps = [s for job in data["jobs"].values() for s in job["steps"]]
    runs = "\n".join(s.get("run", "") for s in steps)
    uses = [s.get("uses", "") for s in steps]
    assert any(u.startswith("actions/checkout@") for u in uses)
    assert any(u.startswith("astral-sh/setup-uv@") for u in uses)
    assert "uv sync --extra dev" in runs
    assert "pytest" in runs
    assert "load_gates" in runs  # gates.yaml inválido quebra o CI
    assert not any("ANTHROPIC_API_KEY" in str(s) for s in steps)  # sem chave de API no CI
