"""`restaurar`: recria as versões em produção numa máquina nova, a partir dos relatórios versionados."""
import json

import pytest

from zerodesperdicio import config
from zerodesperdicio.mlops import registry, restaurar
from zerodesperdicio.mlops.gates import load_gates


@pytest.fixture
def maquina(registry_env, monkeypatch):
    """Máquina nova com os arquivos que viriam do git e do DVC. Nomes de modelo exclusivos do teste."""
    nomes = {m: f"{registry_env}-{m}" for m in ("zd-rag-receitas", "zd-frescor", "zd-rag-documentos")}
    reais = load_gates()
    monkeypatch.setattr(restaurar.gates_mod, "load_gates", lambda: {nomes[m]: reais[m] for m in nomes})
    raiz = config.root()
    modos = {m: {"recall@1": .5, "recall@5": .8, "recall@10": .81, "mrr": .5}
             for m in ("semantic", "lexical", "hybrid", "pref_hybrid")}
    metricas = {k: .9 for k in ("acuracia", "f1_macro", "f1_fresco", "f1_estragado", "recall_estragado")}
    arquivos = {
        "reports/retrieval_eval.json": modos | {"n": 300, "seed": 42, "keep": .7, "corpus_size": 2},
        "data/processed/manifest.json": {},
        "data/index/index_manifest.json": {"model": "m", "recipes_sha256": "a" * 64, "count": 2},
        "reports/frescor_eval.json": {"dataset": {"test_files": ["x.jpg"]},
                                      "modelos": {"v2_classificador_treinado": metricas}},
    }
    for rel, conteudo in arquivos.items():
        (raiz / rel).parent.mkdir(parents=True, exist_ok=True)
        (raiz / rel).write_text(json.dumps(conteudo), encoding="utf-8")
    (raiz / "models" / "frescor").mkdir(parents=True)
    (raiz / "models" / "frescor" / "classificador.joblib").write_bytes(b"modelo")
    return nomes


def test_registra_promove_e_nao_repete(maquina):
    r = restaurar.restaurar(by="t", nomes=maquina)
    assert r["zd-rag-receitas"].startswith("produção = v1") and r["zd-frescor"].startswith("produção = v1")
    assert "dvc pull" in r["zd-rag-documentos"]  # faltam os arquivos dos documentos
    assert registry.production(maquina["zd-frescor"]).params["arquivo_modelo"] == "classificador.joblib"
    r2 = restaurar.restaurar(by="t", nomes=maquina)
    assert "já tem produção" in r2["zd-frescor"] and registry.production(maquina["zd-frescor"]).version == 1


def test_relatorio_de_outra_base_nao_e_registrado(maquina):
    caminho = config.root() / "data" / "index" / "index_manifest.json"
    caminho.write_text(json.dumps({"model": "m", "recipes_sha256": "b" * 64, "count": 99}))
    r = restaurar.restaurar(by="t", nomes=maquina)
    assert "outra base" in r["zd-rag-receitas"] and registry.production(maquina["zd-rag-receitas"]) is None
