"""O app usa pesos e número de trechos da versão `producao` de zd-rag-documentos; a CI confere o relatório."""
import json
from types import SimpleNamespace

from zerodesperdicio.agents import Orchestrator
from zerodesperdicio.mlops import documentos, registry, relatorios
from zerodesperdicio.mlops.gates import GateSpec


def _versao(model, pesos, k):
    v = registry.log_candidate(model, params={"pesos": json.dumps(pesos), "k_trechos": str(k)},
                               metrics={"a": 1.0}, artifacts={}, eval_set="s")
    registry.promote(model, v.version, by="t", gates={model: GateSpec({"a": 0.5}, {}, 0.1)})
    return v.version


def test_le_pesos_e_trechos_da_producao(registry_env):
    pesos = {"semantic": 0.2, "lexical": 1.0, "heading": 0.5}
    n = _versao(registry_env, pesos, 6)
    c = documentos.config_de_producao(model=registry_env)
    assert (c.versao, c.pesos, c.k, c.aviso) == (n, pesos, 6, None)


def test_sem_producao_ou_com_versao_quebrada_usa_o_padrao(registry_env):
    c = documentos.config_de_producao(model=registry_env)
    assert (c.versao, c.pesos, c.k) == (None, None, None) and c.aviso
    _versao(registry_env, {"semantic": "muito"}, 0)
    c = documentos.config_de_producao(model=registry_env)
    assert c.pesos is None and c.k is None and "inválida" in c.aviso


def test_orquestrador_aplica_a_configuracao_ao_indice():
    orch = Orchestrator.__new__(Orchestrator)
    orch._docs, orch._docs_error = SimpleNamespace(weights={"semantic": 9}), None
    orch.docs_weights = {"semantic": 0.1, "lexical": 1.0, "heading": 1.0}
    assert orch.docs_index().weights == orch.docs_weights
    orch.docs_weights = None
    orch._docs.weights = {"semantic": 9}
    assert orch.docs_index().weights == {"semantic": 9}


def test_ci_confere_o_relatorio_dos_documentos(tmp_path):
    bom = {"hybrid": {"page_recall@5": 0.87, "mrr": 0.74}, "router": {"acuracia": 0.96, "eval_set": "r"},
           "answers": {"metrics": {"citacoes_validas": 1.0, "pagina_citada_correta": 0.77,
                                   "afirmacoes_seguro": 0.0}}, "eval_set": "d"}
    (tmp_path / "docs_retrieval_eval.json").write_text(json.dumps(bom))
    assert relatorios.conferir(tmp_path)["zd-rag-documentos"].aprovado
    bom["router"]["acuracia"] = 0.5
    (tmp_path / "docs_retrieval_eval.json").write_text(json.dumps(bom))
    assert not relatorios.conferir(tmp_path)["zd-rag-documentos"].aprovado
