"""LLMOps: cada explicação vira um evento em data/telemetry/llm_calls.jsonl; o resumo alimenta o monitoramento."""
from __future__ import annotations

import json
from datetime import date

import pytest

from conftest import FakeEmbedder, make_recipe
from zerodesperdicio import config, telemetry
from zerodesperdicio.agents import Orchestrator, Request
from zerodesperdicio.explain import PROMPT_VERSION, explain, prompt_hash
from zerodesperdicio.index import VectorIndex
from zerodesperdicio.ingredient_rules import STAPLES
from zerodesperdicio.llm import LLMError
from zerodesperdicio.pantry import PantryItem, assess
from zerodesperdicio.ranking import Weights, score_recipe

TODAY = date(2026, 11, 10)
ENTRIES = assess([PantryItem("ovos", expires_on=TODAY), PantryItem("tomate")], TODAY)
SUGG = [score_recipe(make_recipe("r1", "Omelete", ["ovo", "tomate"]), ENTRIES, staples=STAPLES,
                     semantic=0.5, weights=Weights())]


@pytest.fixture(autouse=True)
def _caminho_padrao(monkeypatch):
    """Aqui os testes usam ZD_HOME, para conferir o caminho padrão do log."""
    monkeypatch.delenv("ZD_TELEMETRY_FILE", raising=False)


def test_env_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_TELEMETRY_FILE", str(tmp_path / "x.jsonl"))
    assert config.telemetry_file() == tmp_path / "x.jsonl"


class FakeLLM:
    name = "fake-llm"

    def __init__(self, answer=None, error=None):
        self.answer, self.error = answer, error

    def complete(self, system, user):
        if self.error:
            raise self.error
        return self.answer


# ---- motivo de cada explicação ----

@pytest.mark.parametrize("llm,source,reason", [
    (None, "regras", "sem_llm"),
    (FakeLLM("Faça a omelete [R1]."), "llm", None),
    (FakeLLM(error=LLMError("sem rede")), "regras", "erro_llm"),
    (FakeLLM(error=LLMError("O modelo recusou o pedido.")), "regras", "recusa"),
    (FakeLLM("Faça a omelete."), "regras", "sem_citacao"),
    (FakeLLM("Faça a [R7]."), "regras", "citacao_inexistente"),
])
def test_explain_reason(llm, source, reason):
    e = explain(SUGG, ENTRIES, llm)
    assert e.source == source and e.reason == reason


def test_explain_without_suggestions_reason():
    assert explain([], ENTRIES, None).reason == "sem_sugestoes"


def test_prompt_version_and_hash():
    assert PROMPT_VERSION.startswith("explicacao-v")
    assert len(prompt_hash()) == 12 and prompt_hash() == prompt_hash()


# ---- gravação e leitura ----

def _event(**kw):
    base = {"origem": "llm", "modelo": "m", "prompt_versao": "explicacao-v1", "prompt_hash": "abc",
            "motivo": None, "erro": None, "ms": 100.0, "n_sugestoes": 3}
    base.update(kw)
    return base


def test_log_and_read(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    telemetry.log_event(_event())
    telemetry.log_event(_event(origem="regras", motivo="sem_citacao", ms=50.0))
    evs = telemetry.read_events()
    assert [e["origem"] for e in evs] == ["llm", "regras"]
    assert all("quando" in e for e in evs)
    assert config.telemetry_file() == tmp_path / "data" / "telemetry" / "llm_calls.jsonl"


def test_read_ignores_bad_lines_and_missing_file(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    assert telemetry.read_events() == []
    f = config.telemetry_file()
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(_event()) + "\n{quebrado\n\n[1,2]\n", encoding="utf-8")
    assert len(telemetry.read_events()) == 1


def test_log_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "telemetry").write_text("isto é um arquivo, não uma pasta")
    telemetry.log_event(_event())  # não lança


def test_summarize():
    evs = [_event(ms=100.0), _event(ms=300.0),
           _event(origem="regras", motivo="sem_citacao", ms=200.0),
           _event(origem="regras", motivo="citacao_inexistente", ms=200.0),
           _event(origem="regras", motivo="recusa", ms=50.0),
           _event(origem="regras", motivo="erro_llm", erro="rede", ms=10.0),
           _event(origem="regras", motivo="sem_llm", modelo=None, ms=1.0)]
    s = telemetry.summarize(evs)
    assert s["explicacoes"] == 7
    assert s["chamadas_llm"] == 6  # sem_llm não chama o LLM
    assert s["respostas_aceitas"] == 2
    assert s["barradas_por_citacao"] == 2
    assert s["recusas"] == 1 and s["erros"] == 1
    assert s["taxa_barradas"] == pytest.approx(2 / 6)
    assert s["taxa_fallback"] == pytest.approx(4 / 6)
    assert s["p95_ms_llm"] == pytest.approx(300.0, rel=0.2)


def test_summarize_empty():
    s = telemetry.summarize([])
    assert s["explicacoes"] == 0 and s["taxa_barradas"] is None and s["p95_ms_llm"] is None


def test_summary_by_prompt_version():
    evs = [_event(prompt_versao="explicacao-v1"), _event(prompt_versao="explicacao-v1", origem="regras",
                                                          motivo="sem_citacao"),
           _event(prompt_versao="explicacao-v2")]
    rows = {r["prompt_versao"]: r for r in telemetry.by_prompt_version(evs)}
    assert rows["explicacao-v1"]["chamadas_llm"] == 2 and rows["explicacao-v1"]["taxa_barradas"] == 0.5
    assert rows["explicacao-v2"]["taxa_barradas"] == 0.0


# ---- o orquestrador grava um evento por explicação, sem dados da despensa ----

def test_orchestrator_logs_one_event_without_pantry_text(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    recipes = [make_recipe("r1", "Omelete", ["ovo", "tomate"])]
    vec = VectorIndex(tmp_path / "idx", FakeEmbedder())
    vec.build(recipes, "x")
    orch = Orchestrator(recipes, vec, FakeLLM("Faça a omelete [R1]."))
    orch.handle(Request(items=[PantryItem("ovos", "6, presente da vovó")], today=TODAY))
    evs = telemetry.read_events()
    assert len(evs) == 1
    e = evs[0]
    assert e["origem"] == "llm" and e["modelo"] == "fake-llm" and e["prompt_versao"] == PROMPT_VERSION
    assert e["n_sugestoes"] == 1 and e["ms"] >= 0
    assert "vovó" not in json.dumps(e, ensure_ascii=False)


def test_orchestrator_empty_pantry_logs_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    vec = VectorIndex(tmp_path / "idx", FakeEmbedder())
    vec.build([make_recipe("r1", "Omelete", ["ovo", "tomate"])], "x")
    Orchestrator([make_recipe("r1", "Omelete", ["ovo", "tomate"])], vec, None).handle(Request(items=[], today=TODAY))
    assert telemetry.read_events() == []
