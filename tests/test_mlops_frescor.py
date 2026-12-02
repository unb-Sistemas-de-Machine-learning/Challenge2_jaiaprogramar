"""zd-frescor no registro: o relatório do treino de visão (PR #1) vira candidata, com o modelo .joblib."""
from __future__ import annotations

import copy
import json

import pytest

from zerodesperdicio.mlops import frescor, registry
from zerodesperdicio.mlops.__main__ import main
from zerodesperdicio.mlops.gates import GateSpec

REPORT = {
    "dataset": {
        "total_originais": 79, "total_treino_augmentado": 354, "total_teste": 20,
        "fresco": 41, "estragado": 38, "files_hash": "d1ffd69f020afeb5",
        "train_files": ["fresco/a.jpg", "estragado/b.jpg"],
        "test_files": ["fresco/c.jpg", "estragado/d.jpg"],
    },
    "modelos": {
        "v1_clip_zero_shot": {"acuracia": 0.8, "f1_macro": 0.79, "f1_fresco": 0.83, "f1_estragado": 0.75,
                              "recall_estragado": 0.6},
        "v2_classificador_treinado": {"acuracia": 0.95, "f1_macro": 0.95, "f1_fresco": 0.947,
                                      "f1_estragado": 0.952, "recall_estragado": 1.0,
                                      "matriz_confusao": [[9, 1], [0, 10]]},
    },
}
GATES = {"zd-frescor": GateSpec(minimos={"f1_macro": 0.85, "recall_estragado": 0.85}, maximos={}, tolerancia=0.01)}


def _files(tmp_path, report=REPORT):
    rep = tmp_path / "vision_eval.json"
    rep.write_text(json.dumps(report), encoding="utf-8")
    mod = tmp_path / "freshness_classifier.joblib"
    mod.write_bytes(b"modelo-binario")
    return rep, mod


def test_metrics_from_report():
    m = frescor.metrics_from_report(REPORT)
    assert m["f1_macro"] == 0.95 and m["recall_estragado"] == 1.0
    assert m["baseline_f1_macro"] == 0.79 and m["ganho_f1_macro"] == pytest.approx(0.16)


def test_old_report_without_recall_is_refused():
    old = copy.deepcopy(REPORT)
    del old["modelos"]["v2_classificador_treinado"]["recall_estragado"]
    with pytest.raises(ValueError, match="recall_estragado"):
        frescor.metrics_from_report(old)


def test_eval_set_id_depends_on_test_files():
    other = copy.deepcopy(REPORT)
    other["dataset"]["test_files"] = ["fresco/x.jpg", "estragado/d.jpg"]
    a, b = frescor.eval_set_id(REPORT), frescor.eval_set_id(other)
    assert a.startswith("fotos_teste:n=2:arquivos=") and a != b
    shuffled = copy.deepcopy(REPORT)
    shuffled["dataset"]["test_files"].reverse()
    assert frescor.eval_set_id(shuffled) == a  # a ordem da lista não muda o conjunto


def test_eval_set_id_requires_test_files():
    old = copy.deepcopy(REPORT)
    del old["dataset"]["test_files"]
    with pytest.raises(ValueError, match="test_files"):
        frescor.eval_set_id(old)


def test_register_candidate_logs_model_file_and_promotes(registry_env, tmp_path):
    m = registry_env
    rep, mod = _files(tmp_path)
    v = frescor.register_candidate(rep, mod, model=m)
    got = registry.get_version(m, v.version)
    assert got.metrics["f1_macro"] == 0.95
    assert got.params["files_hash"] == "d1ffd69f020afeb5" and got.params["n_teste"] == "20"
    assert registry.load_artifact(got, "vision_eval.json")["dataset"]["total_teste"] == 20
    assert registry.artifact_file(got, "freshness_classifier.joblib").read_bytes() == b"modelo-binario"
    assert registry.promote(m, v.version, by="p", gates={m: GATES["zd-frescor"]}).aprovado


def test_worse_retrain_is_refused_and_rollback_works(registry_env, tmp_path):
    m = registry_env
    g = {m: GATES["zd-frescor"]}
    rep, mod = _files(tmp_path)
    v1 = frescor.register_candidate(rep, mod, model=m)
    registry.promote(m, v1.version, by="p", gates=g)
    worse = copy.deepcopy(REPORT)
    worse["modelos"]["v2_classificador_treinado"]["f1_macro"] = 0.90  # caiu 0,05 > tolerância 0,01
    (tmp_path / "retreino").mkdir()
    rep2, _ = _files(tmp_path / "retreino", worse)
    v2 = frescor.register_candidate(rep2, mod, model=m)
    r = registry.promote(m, v2.version, by="p", gates=g)
    assert not r.aprovado and any("f1_macro" in x for x in r.razoes)
    assert registry.production(m).version == v1.version


def test_missing_files_give_clear_error(registry_env, tmp_path):
    rep, mod = _files(tmp_path)
    with pytest.raises(registry.RegistryError, match="relatório"):
        frescor.register_candidate(tmp_path / "nao_existe.json", mod, model=registry_env)
    with pytest.raises(registry.RegistryError, match="modelo"):
        frescor.register_candidate(rep, tmp_path / "nao_existe.joblib", model=registry_env)


def test_makefile_registrar_frescor():
    import subprocess
    from pathlib import Path

    out = subprocess.run(["make", "-n", "registrar-frescor"], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, check=True, timeout=30).stdout
    assert "-m zerodesperdicio.mlops registrar-frescor" in out


def test_cli_registrar_frescor(registry_env, tmp_path, capsys, monkeypatch):
    rep, mod = _files(tmp_path)
    monkeypatch.setattr(frescor, "MODEL", registry_env)
    assert main(["registrar-frescor", "--relatorio", str(rep), "--modelo", str(mod)]) == 0
    out = capsys.readouterr().out
    assert "candidata v1" in out and "make promote" in out
    assert main(["registrar-frescor", "--relatorio", str(tmp_path / "x.json"), "--modelo", str(mod)]) == 2
