"""Aba Monitoramento: versões em produção de cada modelo, lidas do registro sem derrubar o app."""
from zerodesperdicio import app_support
from zerodesperdicio.mlops import registry
from zerodesperdicio.mlops.gates import GateSpec


def test_registry_overview(registry_env):
    m, outro = registry_env, registry_env + "-b"
    registry.log_candidate(m, params={}, metrics={"recall": 0.9, "extra": 1.0}, artifacts={}, eval_set="s")
    registry.promote(m, 1, by="p", gates={m: GateSpec(minimos={"recall": 0.8}, maximos={}, tolerancia=0.02)})
    rows = {r["modelo"]: r for r in app_support.registry_overview({m: ["recall"], outro: ["recall"]})}
    assert rows[m]["producao"] == "v1" and rows[m]["metricas"] == "recall=0.900"
    assert rows[m]["desde"]  # data da promoção
    assert rows[outro]["producao"] == "nenhuma"


def test_registry_overview_registry_down(monkeypatch):
    def boom(model):
        raise registry.RegistryError("fora do ar")

    monkeypatch.setattr(registry, "production", boom)
    rows = app_support.registry_overview({"zd-frescor": ["f1_macro"]})
    assert rows[0]["producao"] == "indisponível" and "fora do ar" in rows[0]["metricas"]
