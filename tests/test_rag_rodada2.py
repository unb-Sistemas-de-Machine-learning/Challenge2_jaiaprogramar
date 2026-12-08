"""Rodada 2 da recuperação: preferência medida, conjunto inclui a base, embedder da configuração."""
import pytest

from zerodesperdicio import agents, app_support
from zerodesperdicio.mlops import rag, registry
from zerodesperdicio.rag_config import RagConfig

RESULTADO = {m: {"recall@1": 0.1, "recall@5": 0.2, "recall@10": 0.3, "mrr": 0.2}
             for m in ("semantic", "lexical", "hybrid", "pref_hybrid")} | {"n": 3, "seed": 1, "keep": 0.7}


def test_metricas_incluem_a_busca_com_preferencia():
    m = rag.metrics_from_eval(RESULTADO)
    assert len(m) == 16 and {"pref_hybrid_recall_at_10", "pref_hybrid_mrr"} <= set(m)


def test_conjunto_de_avaliacao_muda_quando_a_base_muda():
    a, b = rag.eval_set_id(RESULTADO, "a" * 64), rag.eval_set_id(RESULTADO, "b" * 64)
    assert a != b and a.endswith(":dados=" + "a" * 12)


def test_producao_avaliada_com_outra_base_avisa_e_mantem_a_configuracao(registry_env):
    v = rag.register_candidate(RESULTADO, RagConfig(), "a" * 64, model=registry_env)
    from zerodesperdicio.mlops.gates import GateSpec
    registry.promote(registry_env, v.version, by="t", gates={registry_env: GateSpec({"hybrid_mrr": 0.1}, {}, 0.1)})
    cfg, info = rag.production_config(None, recipes_sha256="b" * 64, model=registry_env)
    assert info.version == v.version and "outra base" in info.warning
    assert rag.production_config(None, recipes_sha256="a" * 64, model=registry_env)[1].warning is None
    kind, texto = app_support.production_message(info)
    assert kind == "warning" and f"v{v.version}" in texto and "outra base" in texto


def test_indice_de_outro_modelo_nao_e_misturado():
    with pytest.raises(agents.DataNotReady, match="gere o índice de novo"):
        agents.load_orchestrator(RagConfig(), manifest={"model": "outro-modelo"})
