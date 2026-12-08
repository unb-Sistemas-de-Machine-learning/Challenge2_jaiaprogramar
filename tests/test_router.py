import json

import pytest

from zerodesperdicio import config
from zerodesperdicio.docs_eval import evaluate_router
from zerodesperdicio.router import DOCUMENTOS, RECEITAS, find_foods, route

FOODS = frozenset({"tomate", "banana", "alface", "abobrinha", "ovo", "frango", "batata"})


@pytest.mark.parametrize("q", ["O que posso fazer com abobrinha e ovos?", "Quero uma receita de bolo de banana",
                               "Uma sobremesa com banana", "Tenho frango e batata"])
def test_recipe_questions(q):
    assert route(q, FOODS).bases == (RECEITAS,)


@pytest.mark.parametrize("q", ["Como guardar alface para ela não murchar?", "Lavar as verduras com vinagre mata os micróbios?",
                               "Qual é a regra de ouro do Guia Alimentar?", "Posso colocar banana na geladeira?"])
def test_docs_questions(q):
    assert route(q, FOODS).bases == (DOCUMENTOS,)


@pytest.mark.parametrize("q", ["O tomate está ficando mole, o que eu faço?", "A banana está muito madura",
                               "Os tomates estão começando a estragar"])
def test_food_at_risk_goes_to_both(q):
    r = route(q, FOODS)
    assert set(r.bases) == {RECEITAS, DOCUMENTOS}
    assert r.foods


def test_alert_always_both():
    assert set(route("tomate", FOODS, alert=True).bases) == {RECEITAS, DOCUMENTOS}


def test_general_question_without_cues_goes_to_docs():
    assert route("Bom dia!", FOODS).bases == (DOCUMENTOS,)


def test_find_foods_plural_and_accents():
    assert find_foods("Os tomates e as bananas", FOODS) == ("tomate", "banana")
    assert find_foods("nada aqui", FOODS) == ()


def test_router_eval_set_is_labeled_and_passes():
    path = config.docs_eval_path().parent / "router_questions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 50 and all(set(r["bases"]) <= {RECEITAS, DOCUMENTOS} and r["bases"] for r in rows)
    res = evaluate_router(FOODS, path)
    assert res["acuracia"] >= 0.9 and res["eval_set"].startswith("router_questions:sha256=")
