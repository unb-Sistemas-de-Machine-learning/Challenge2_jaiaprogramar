"""O app usa o classificador marcado como produção; correções e tokens aparecem no monitoramento."""
from types import SimpleNamespace

from zerodesperdicio import app_support, feedback, telemetry
from zerodesperdicio.llm import ClaudeLLM
from zerodesperdicio.mlops import frescor, registry


def test_sem_versao_em_producao_usa_o_modelo_do_repositorio_e_avisa(registry_env):
    m = frescor.modelo_de_producao(model=registry_env)
    assert m.caminho is None and m.versao is None and "repositório" in m.aviso


def test_carrega_o_arquivo_da_versao_em_producao(registry_env, tmp_path):
    arq = tmp_path / "classificador.joblib"
    arq.write_bytes(b"modelo")
    v = registry.log_candidate(registry_env, params={"arquivo_modelo": arq.name, "treinado_em": "2026-12-07"},
                               metrics={"f1_macro": 0.9}, artifacts={}, eval_set="x", files=[arq])
    gates = {registry_env: __import__("zerodesperdicio.mlops.gates", fromlist=["GateSpec"]).GateSpec(
        {"f1_macro": 0.5}, {}, 0.01)}
    registry.promote(registry_env, v.version, by="t", gates=gates)
    m = frescor.modelo_de_producao(model=registry_env)
    assert m.versao == v.version and m.caminho.read_bytes() == b"modelo" and m.treinado_em == "2026-12-07"


def test_registro_fora_do_ar_nao_derruba(monkeypatch):
    def cai(_):
        raise RuntimeError("fora do ar")

    monkeypatch.setattr(registry, "production", cai)
    m = frescor.modelo_de_producao()
    assert m.caminho is None and m.aviso


def test_orquestrador_monta_o_agente_com_o_modelo_indicado(monkeypatch, tmp_path):
    import zerodesperdicio.vision.agent as agent_mod
    import zerodesperdicio.vision.train_classifier as tc
    from zerodesperdicio.agents import Orchestrator

    visto = {}
    monkeypatch.setattr(tc, "FreshnessClassifierService",
                        lambda model_path=None: visto.setdefault("caminho", model_path))
    monkeypatch.setattr(agent_mod, "VisionAgent",
                        lambda servico=None: SimpleNamespace(run_trace=lambda *a: "ok"))
    orch = Orchestrator.__new__(Orchestrator)
    orch._vision, orch.vision_model_path = None, tmp_path / "m.joblib"
    assert orch.analisar_foto(b"x", "tomate")[0] == "ok"
    assert visto["caminho"] == tmp_path / "m.joblib"


def test_llm_guarda_os_tokens_da_ultima_chamada():
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="oi")],
                           usage=SimpleNamespace(input_tokens=120, output_tokens=30))
    cliente = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: resp))
    llm = ClaudeLLM(client=cliente, model="modelo-sem-fallback")
    llm.complete("s", "u")
    assert llm.last_usage == {"tokens_entrada": 120, "tokens_saida": 30}


def test_resumo_soma_os_tokens():
    s = telemetry.summarize([{"motivo": None, "origem": "llm", "tokens_entrada": 100, "tokens_saida": 20},
                             {"motivo": None, "origem": "llm"}])
    assert (s["tokens_entrada"], s["tokens_saida"]) == (100, 20)
