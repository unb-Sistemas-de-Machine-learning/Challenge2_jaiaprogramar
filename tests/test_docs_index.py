import json

import pytest

from conftest import FakeEmbedder
from zerodesperdicio.docs_eval import Question, evaluate, first_hit, load_questions, metrics, eval_set_id
from zerodesperdicio.docs_index import DocsIndex, expand, read_manifest_docs, rrf, tokenize
from zerodesperdicio.docs_pipeline import SOURCES_BY_ID, Chunk

CHUNKS = [
    Chunk("cozinha_flv:p25:c0", "cozinha_flv", 25, "Tomate",
          "Tomate COMO ARMAZENAR se maduro, o tomate deve ser conservado em geladeira por uma semana."),
    Chunk("cozinha_flv:p11:c1", "cozinha_flv", 11, "Banana",
          "Banana COMO ARMAZENAR Deixe amadurecer em temperatura ambiente. Não leve à geladeira."),
    Chunk("guia_alimentar:p88:c0", "guia_alimentar", 88, "",
          "Frutas, legumes e verduras não devem ser consumidos caso tenham partes estragadas, mofadas "
          "ou com coloração ou textura alterada."),
    Chunk("guia_alimentar:p41:c0", "guia_alimentar", 41, "",
          "Alimentos ultraprocessados são formulações industriais feitas de substâncias extraídas de alimentos."),
    Chunk("cozinha_flv:p72:c0", "cozinha_flv", 72, "Torta de Tomate",
          "Torta de Tomate INGREDIENTES 3 tomates MODO DE PREPARO asse o tomate.", kind="receita"),
]


@pytest.fixture()
def idx(tmp_path):
    i = DocsIndex(tmp_path / "docs", FakeEmbedder())
    i.build(CHUNKS, "sha")
    return i


def test_tokenize_folds_accents_plural_and_stopwords():
    assert tokenize("Os tomates estão na geladeira") == ["tomate", "geladeira"]


def test_expand_adds_synonyms():
    assert {"armazenar", "conservar"} <= set(expand(["guardar"]))


def test_rrf_weights():
    assert rrf([["a", "b"], ["b", "a"]], weights=[2.0, 1.0])[0][0] == "a"
    assert rrf([["a", "b"], ["b", "a"]], weights=[1.0, 2.0])[0][0] == "b"


def test_recipes_are_not_indexed(idx, tmp_path):
    assert idx.count() == 4
    assert "cozinha_flv:p72:c0" not in {c.id for c in idx.chunks}
    assert read_manifest_docs(tmp_path / "docs")["include_recipes"] is False


def test_include_recipes_flag(tmp_path):
    i = DocsIndex(tmp_path / "d2", FakeEmbedder(), include_recipes=True)
    i.build(CHUNKS, "sha")
    assert i.count() == 5


def test_lexical_uses_synonyms(idx):
    hits = idx.lexical("onde guardar o tomate?", 3)
    assert hits[0][0] == "cozinha_flv:p25:c0"


def test_heading_match(idx):
    assert [c for c, _ in idx.by_heading("posso por banana na geladeira?", 5)] == ["cozinha_flv:p11:c1"]


@pytest.mark.parametrize("q,expected", [
    ("Posso colocar banana na geladeira?", ("cozinha_flv", 11)),
    ("O tomate está mole, guardo onde?", ("cozinha_flv", 25)),
    ("fruta com parte mofada pode comer?", ("guia_alimentar", 88)),
])
def test_hybrid_finds_right_page(idx, q, expected):
    top = idx.search(q, 2)
    assert (top[0].chunk.doc_id, top[0].chunk.page) == expected
    assert top[0].citation.endswith(f"p. {expected[1]}")


def test_search_reopened_index(idx, tmp_path):
    again = DocsIndex(tmp_path / "docs", FakeEmbedder(), CHUNKS)
    assert again.count() == 4
    assert again.search("ultraprocessados", 1)[0].chunk.page == 41


def test_unknown_mode(idx):
    with pytest.raises(ValueError):
        idx.search("x", 1, mode="magico")


def test_metrics_and_first_hit(idx):
    hits = idx.search("banana geladeira", 3)
    assert first_hit(hits, frozenset({("cozinha_flv", 11)})) == 1
    assert first_hit(hits, frozenset({("cozinha_flv", 999)})) is None
    m = metrics([1, 3, None, 2], ks=(1, 3))
    assert m == {"page_recall@1": 0.25, "page_recall@3": 0.75, "mrr": round((1 + 1 / 3 + 1 / 2) / 4, 4)}


def test_evaluate_shapes(idx):
    qs = [Question("a", "banana na geladeira?", frozenset({("cozinha_flv", 11)})),
          Question("b", "o que é ultraprocessado?", frozenset({("guia_alimentar", 41)}))]
    res = evaluate(idx, qs, ks=(1, 3))
    assert res["n"] == 2 and set(res) >= {"semantic", "lexical", "hybrid", "per_question"}
    assert res["hybrid"]["page_recall@3"] == 1.0


def test_question_set_is_valid():
    qs = load_questions()
    assert len(qs) == 30
    assert len({q.id for q in qs}) == 30
    for q in qs:
        assert q.question.strip() and q.answer.strip() and q.expected
        assert all(doc in SOURCES_BY_ID and page > 0 for doc, page in q.expected)


def test_eval_set_id_changes_with_content(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps({"id": "a", "question": "x", "expected": [["guia_alimentar", 1]]}) + "\n")
    a = eval_set_id(f)
    f.write_text(json.dumps({"id": "a", "question": "y", "expected": [["guia_alimentar", 1]]}) + "\n")
    assert a != eval_set_id(f) and a.startswith("docs_questions:sha256=")
