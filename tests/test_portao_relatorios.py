"""Portão de métricas da CI: confere os relatórios versionados contra mlops/gates.yaml."""
import json

from zerodesperdicio.mlops import relatorios
from zerodesperdicio.mlops.__main__ import main


def _grava(pasta, recall=0.81, f1=0.95):
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "retrieval_eval.json").write_text(json.dumps({"hybrid": {"recall@10": recall, "mrr": 0.49},
                                                           "pref_hybrid": {"recall@10": 0.7, "mrr": 0.4}}))
    metricas = {k: f1 for k in ("acuracia", "f1_macro", "f1_fresco", "f1_estragado", "recall_estragado")}
    (pasta / "frescor_eval.json").write_text(json.dumps({"modelos": {"v2_classificador_treinado": metricas}}))
    (pasta / "docs_retrieval_eval.json").write_text(json.dumps({
        "hybrid": {"page_recall@5": 0.87, "mrr": 0.74}, "router": {"acuracia": 0.96, "eval_set": "r"},
        "answers": {"metrics": {"citacoes_validas": 1.0, "pagina_citada_correta": 0.77,
                                "afirmacoes_seguro": 0.0}}, "eval_set": "d"}))


def test_relatorios_bons_passam(tmp_path):
    _grava(tmp_path)
    assert all(r.aprovado for r in relatorios.conferir(tmp_path).values())


def test_metrica_abaixo_do_minimo_ou_relatorio_ausente_reprova(tmp_path):
    _grava(tmp_path, recall=0.5)
    (tmp_path / "frescor_eval.json").unlink()
    r = relatorios.conferir(tmp_path)
    assert not r["zd-rag-receitas"].aprovado and not r["zd-frescor"].aprovado


def test_comando_devolve_codigo_de_erro(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    _grava(tmp_path / "reports", f1=0.2)
    assert main(["conferir-relatorios"]) == 1
    assert "zd-frescor: RECUSADO" in capsys.readouterr().out
