from datetime import date

import pytest

from conftest import FakeEmbedder, make_recipe
from zerodesperdicio import telemetry
from zerodesperdicio.agents import Orchestrator, alert_question
from zerodesperdicio.docs_answer import answer, citations, safe_claims
from zerodesperdicio.docs_eval import Question, evaluate_answers, judge_faithfulness
from zerodesperdicio.docs_index import DocsIndex
from zerodesperdicio.docs_pipeline import Chunk
from zerodesperdicio.index import VectorIndex
from zerodesperdicio.llm import LLMRefusal
from zerodesperdicio.mlops import documentos
from zerodesperdicio.pantry import PantryItem

TODAY = date(2026, 12, 7)
CHUNKS = [
    Chunk("cozinha_flv:p25:c0", "cozinha_flv", 25, "Tomate",
          "Tomate COMO ARMAZENAR. Se maduro, o tomate deve ser conservado em geladeira por uma semana."),
    Chunk("guia_alimentar:p88:c0", "guia_alimentar", 88, "",
          "Frutas, legumes e verduras não devem ser consumidos caso tenham partes estragadas, mofadas "
          "ou com textura alterada."),
    Chunk("cozinha_flv:p20:c0", "cozinha_flv", 20, "Alface",
          "Alface COMO ARMAZENAR. Envolva o pé em papel-toalha úmido e guarde na gaveta de legumes."),
]
RECIPES = [
    make_recipe("r1", "Molho de tomate", ["tomate", "cebola", "sal"]),
    make_recipe("r2", "Omelete", ["ovo", "sal"]),
    make_recipe("r3", "Salada de alface", ["alface", "sal"]),
]


class FakeLLM:
    name = "fake"

    def __init__(self, reply="Guarde o tomate maduro na geladeira por uma semana [D1]. Faça um molho [R1]."):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def docs(tmp_path):
    i = DocsIndex(tmp_path / "docs", FakeEmbedder())
    i.build(CHUNKS, "sha")
    return i


def make_orch(tmp_path, docs, llm):
    vec = VectorIndex(tmp_path / "idx", FakeEmbedder())
    vec.build(RECIPES, "x")
    return Orchestrator(RECIPES, vec, llm, docs=docs)


def test_citations_and_safe_claims():
    assert citations("a [D1] b [D2] c [R1]") == ({1, 2}, {1})
    assert safe_claims("O tomate está seguro para comer.") == 1
    assert safe_claims("Confira o cheiro e, na dúvida, descarte.") == 0


def test_llm_answer_with_valid_citations(docs):
    hits = docs.search("tomate geladeira", 2)
    a = answer("Como guardar tomate?", hits, [], FakeLLM("Na geladeira por uma semana [D1]."))
    assert a.source == "llm" and a.cited == (hits[0],) and a.reason is None


@pytest.mark.parametrize("reply,reason", [
    ("Guarde na geladeira.", "sem_citacao"),
    ("Guarde na geladeira [D9].", "citacao_inexistente"),
    ("Guarde [D1]. Faça a receita [R3].", "citacao_inexistente"),
    ("O tomate está seguro [D1].", "afirmou_seguro"),
    (LLMRefusal("O modelo recusou o pedido."), "recusa"),
    (RuntimeError("boom"), "erro_llm"),
])
def test_bad_llm_answer_falls_back_to_rules_with_pages(docs, reply, reason):
    hits = docs.search("tomate geladeira", 2)
    a = answer("Como guardar tomate?", hits, [], FakeLLM(reply))
    assert a.source == "regras" and a.reason == reason
    assert "p. 25" in a.text and "[D1]" in a.text  # a resposta por regras também cita a página


def test_no_llm_and_no_hits():
    assert answer("x", [], [], None).reason == "sem_trechos"


def test_ask_tomato_going_soft_uses_both_bases(tmp_path, docs):
    llm = FakeLLM()
    orch = make_orch(tmp_path, docs, llm)
    res = orch.ask("O tomate está ficando mole, o que eu faço?", [], TODAY)
    assert set(res.route.bases) == {"receitas", "documentos"}
    assert res.hits and res.suggestions and res.suggestions[0].recipe.id == "r1"
    assert res.answer.source == "llm"
    agents_ = [t.agent for t in res.trace]
    assert agents_[0] == "Roteador" and "Documentos" in agents_ and "Receitas" in agents_ and agents_[-1] == "Resposta"
    ev = telemetry.read_events()[-1]
    assert ev["tipo"] == "pergunta" and ev["prompt_versao"] == "resposta-docs-v1" and "tomate" not in str(ev)


def test_ask_docs_only_does_not_fetch_recipes(tmp_path, docs):
    res = make_orch(tmp_path, docs, None).ask("Como guardar alface?", [PantryItem("ovo")], TODAY)
    assert res.route.bases == ("documentos",) and res.suggestions == []
    assert res.hits[0].chunk.page == 20 and res.answer.source == "regras"


def test_alert_question_routes_to_both(tmp_path, docs):
    res = make_orch(tmp_path, docs, None).ask(alert_question("tomate"), [], TODAY, alert=True)
    assert set(res.route.bases) == {"receitas", "documentos"} and res.suggestions


def test_ask_without_docs_index_warns_and_keeps_recipes(tmp_path, monkeypatch):
    orch = make_orch(tmp_path, None, None)
    monkeypatch.setattr("zerodesperdicio.docs_index.open_index",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("sem base")))
    res = orch.ask("O tomate está ficando mole?", [], TODAY)
    assert res.docs_warning and "sem base" in res.docs_warning
    assert res.hits == [] and res.suggestions


def test_evaluate_answers_and_judge(docs):
    qs = [Question("q1", "Como guardar tomate maduro na geladeira?", frozenset({("cozinha_flv", 25)})),
          Question("q2", "Como armazenar alface?", frozenset({("cozinha_flv", 20)}))]
    rules = evaluate_answers(docs, qs, None, k=2)
    assert rules["origem"] == "regras" and rules["metrics"]["citacoes_validas"] == 1.0
    assert rules["metrics"]["pagina_citada_correta"] == 1.0 and rules["metrics"]["fidelidade"] is None
    judge = FakeLLM('{"afirmacoes": 2, "sustentadas": 1}')
    with_llm = evaluate_answers(docs, qs, FakeLLM("Resposta [D1]."), k=2, judge=judge)
    assert with_llm["metrics"]["taxa_llm"] == 1.0 and with_llm["metrics"]["fidelidade"] == 0.5
    assert judge_faithfulness(FakeLLM("lixo"), "x", []) is None


def test_metrics_for_registry_have_no_at_sign_and_skip_missing():
    res = {"hybrid": {"page_recall@5": 0.8, "mrr": 0.7}, "router": {"acuracia": 0.96},
           "answers": {"metrics": {"citacoes_validas": 1.0, "fidelidade": None}}}
    m = documentos.metrics_from_eval(res)
    assert m == {"hybrid_page_recall_at_5": 0.8, "hybrid_mrr": 0.7, "roteador_acuracia": 0.96,
                 "citacoes_validas": 1.0}


EVAL = {"hybrid": {"page_recall@1": 0.67, "page_recall@3": 0.8, "page_recall@5": 0.87, "mrr": 0.74},
        "eval_set": "docs_questions:sha256=abc", "router": {"acuracia": 0.98, "eval_set": "router_questions:sha256=def"},
        "answers": {"origem": "regras", "metrics": {"citacoes_validas": 1.0, "pagina_citada_correta": 0.8,
                                                     "afirmacoes_seguro": 0.0, "taxa_llm": 0.0, "fidelidade": None}}}


def test_register_promote_and_gate(registry_env):
    from zerodesperdicio.mlops import registry
    from zerodesperdicio.mlops.gates import load_gates

    gates = {registry_env: load_gates()["zd-rag-documentos"]}
    v = documentos.register_candidate(EVAL, {"k_trechos": "4"}, "sha", model=registry_env)
    assert v.params["dados_sha256"] == "sha" and v.metrics["roteador_acuracia"] == 0.98
    assert registry.promote(registry_env, v.version, by="t", gates=gates).aprovado
    worse = {**EVAL, "answers": {**EVAL["answers"], "metrics": {**EVAL["answers"]["metrics"], "afirmacoes_seguro": 1.0}}}
    v2 = documentos.register_candidate(worse, {"k_trechos": "4"}, "sha", model=registry_env)
    res = registry.promote(registry_env, v2.version, by="t", gates=gates)
    assert not res.aprovado and any("afirmacoes_seguro" in r for r in res.razoes)
