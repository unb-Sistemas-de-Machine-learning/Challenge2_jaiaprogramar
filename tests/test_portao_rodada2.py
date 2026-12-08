"""Rodada 2 do portão: limites válidos, métricas só de comparação, conjunto novo e tudo-ou-nada."""
import json

import pytest
import yaml

from zerodesperdicio import config
from zerodesperdicio.mlops import gates as g
from zerodesperdicio.mlops import registry


def _yaml(tmp_path, texto):
    p = tmp_path / "gates.yaml"
    p.write_text(texto, encoding="utf-8")
    return p


@pytest.mark.parametrize("texto", [
    "m: {minimos: {a: .nan}, tolerancia: 0.1}",
    "m: {maximos: {a: .inf}, tolerancia: 0.1}",
    "m: {minimos: {a: 1}, tolerancia: -0.1}",
    "m: {minimos: {a: 1}, tolerancia: .inf}",
    "m: {minimos: {a: 1}, tolerancia: 0.1, comparar: b}",
    "m: {minimos: {a: 1}, tolerancia: 0.1, comparar: ['']}",
    "m: {minimos: {a: 1}, tolerancia: 0.1, comparar: [b, b]}",
])
def test_portao_invalido_e_recusado(tmp_path, texto):
    with pytest.raises(ValueError):
        g.load_gates(_yaml(tmp_path, texto))


SPEC = g.GateSpec({"a": 0.5}, {}, 0.02, ("p",))


def _check(cand, prod, **kw):
    kw.setdefault("candidate_set", "s")
    kw.setdefault("production_set", "s" if prod is not None else None)
    return g.check_gate(SPEC, cand, prod, **kw)


def test_metrica_de_comparacao_so_compara_com_a_producao():
    assert _check({"a": 0.9, "p": 0.48}, {"a": 0.9, "p": 0.50}).aprovado
    assert not _check({"a": 0.9, "p": 0.47}, {"a": 0.9, "p": 0.50}).aprovado
    assert _check({"a": 0.9, "p": 0.01}, None).aprovado          # sem produção não há mínimo absoluto
    assert _check({"a": 0.9, "p": 0.10}, {"a": 0.9}).aprovado    # produção antiga sem a métrica
    assert not _check({"a": 0.9}, None).aprovado                 # mas a candidata precisa tê-la
    assert not _check({"a": 0.9, "p": float("nan")}, None).aprovado


def test_producao_sem_conjunto_recusa():
    r = _check({"a": 0.9, "p": 1}, {"a": 0.9, "p": 1}, production_set=None)
    assert not r.aprovado and "não identifica o conjunto" in " ".join(r.razoes)


def test_conjunto_novo_vale_so_os_limites_absolutos():
    pior = {"a": 0.6, "p": 0.1}
    assert _check(pior, {"a": 0.9, "p": 0.9}, candidate_set="novo", new_set=True).aprovado
    assert not _check({"a": 0.4, "p": 1}, {"a": 0.9}, new_set=True).aprovado


def test_portao_do_repositorio_compara_a_busca_com_preferencia():
    bruto = yaml.safe_load(config.gates_file().read_text(encoding="utf-8"))
    assert bruto["zd-rag-receitas"]["comparar"] == ["pref_hybrid_recall_at_10", "pref_hybrid_mrr"]


# ------------------------------------------------------------ registro

def _gates(model):
    return {model: g.GateSpec({"a": 0.5}, {}, 0.01)}


def _cand(model, a=0.9, conjunto="s"):
    return registry.log_candidate(model, params={}, metrics={"a": a}, artifacts={}, eval_set=conjunto).version


def _log():
    p = config.reports_dir() / "promocoes.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def test_conjunto_novo_exige_motivo_e_fica_no_log(registry_env):
    v1 = _cand(registry_env)
    registry.promote(registry_env, v1, by="t", gates=_gates(registry_env))
    v2 = _cand(registry_env, 0.6, "outro")
    assert not registry.promote(registry_env, v2, by="t", gates=_gates(registry_env)).aprovado
    with pytest.raises(registry.RegistryError, match="motivo"):
        registry.promote(registry_env, v2, by="t", gates=_gates(registry_env), new_set=True)
    r = registry.promote(registry_env, v2, by="t", reason="base nova", gates=_gates(registry_env), new_set=True)
    assert r.aprovado and registry.production(registry_env).version == v2
    assert _log()[-1]["acao"] == "promocao_conjunto_novo"


def test_falha_ao_marcar_mantem_a_producao_e_nao_deixa_marcas(registry_env, monkeypatch):
    v1 = _cand(registry_env)
    registry.promote(registry_env, v1, by="t", gates=_gates(registry_env))
    v2 = _cand(registry_env)
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    def cai(self, *a, **k):
        raise MlflowException("falhou")

    with monkeypatch.context() as m:
        m.setattr(MlflowClient, "set_registered_model_alias", cai)
        with pytest.raises(registry.RegistryError):
            registry.promote(registry_env, v2, by="t", gates=_gates(registry_env))
    assert registry.production(registry_env).version == v1
    assert not [k for k in registry.get_version(registry_env, v2).tags if k.startswith("promovida")]


def test_log_que_falha_restaura_marca_e_tags(registry_env, monkeypatch):
    v1 = _cand(registry_env)
    registry.promote(registry_env, v1, by="primeiro", gates=_gates(registry_env))
    v2 = _cand(registry_env)

    def cai(_):
        raise OSError("disco cheio")

    monkeypatch.setattr(registry, "_append_log", cai)
    with pytest.raises(registry.RegistryError):
        registry.promote(registry_env, v2, by="t", gates=_gates(registry_env))
    assert registry.production(registry_env).version == v1
    assert not [k for k in registry.get_version(registry_env, v2).tags if k.startswith("promovida")]
    assert registry.get_version(registry_env, v1).tags["promovida_por"] == "primeiro"


def test_recusa_com_log_fora_do_ar_ainda_devolve_as_razoes(registry_env, monkeypatch):
    v = _cand(registry_env, 0.1)

    def cai(_):
        raise OSError("disco cheio")

    monkeypatch.setattr(registry, "_append_log", cai)
    r = registry.promote(registry_env, v, by="t", gates=_gates(registry_env))
    assert not r.aprovado and any("não foi possível gravar o log" in x for x in r.razoes)


def test_registro_que_falha_no_meio_marca_o_run_como_falho(registry_env, monkeypatch):
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    visto = {}
    original = MlflowClient.set_terminated

    def anota(self, run_id, status=None, **k):
        visto[run_id] = status
        return original(self, run_id, status, **k)

    def cai(self, *a, **k):
        raise MlflowException("falhou")

    monkeypatch.setattr(MlflowClient, "set_terminated", anota)
    monkeypatch.setattr(MlflowClient, "create_model_version", cai)
    with pytest.raises(registry.RegistryError):
        _cand(registry_env)
    assert "FAILED" in visto.values()


# ------------------------------------------------------------ terminal

def test_conjunto_novo_chega_do_terminal_ao_registro(monkeypatch):
    from zerodesperdicio.mlops.__main__ import main

    visto = {}
    monkeypatch.setattr(registry, "promote",
                        lambda m, v, **k: visto.update(k) or g.GateResult(True, []))
    assert main(["promote", "--model", "m", "--version", "1", "--motivo", "base nova", "--conjunto-novo"]) == 0
    assert visto["new_set"] is True
    main(["promote", "--model", "m", "--version", "1"])
    assert visto["new_set"] is False


def test_make_promote_repassa_conjunto_novo():
    import subprocess

    raiz = config._REPO_ROOT
    com = subprocess.run(["make", "-n", "promote", "MODEL=m", "VERSION=1", "CONJUNTO_NOVO=1"], cwd=raiz,
                         capture_output=True, text=True, timeout=60, check=True).stdout
    assert "--conjunto-novo" in com


def test_relatorio_regravado_nao_marca_o_codigo_como_alterado(monkeypatch):
    chamadas = []

    class Saida:
        stdout = ""

    monkeypatch.setattr(registry.subprocess, "run", lambda cmd, **k: chamadas.append(cmd) or Saida())
    assert registry._git_dirty() == "nao"
    assert ":(exclude)reports" in chamadas[0]
