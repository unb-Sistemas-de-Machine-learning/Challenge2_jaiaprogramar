"""Correções das pessoas sobre a visão e o gatilho de retreino (ADR 0007)."""
import io
import json

from PIL import Image

from zerodesperdicio import feedback


def _foto(cor="red") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), cor).save(buf, format="PNG")
    return buf.getvalue()


def test_correcao_guarda_a_foto_sem_metadados_e_diz_se_o_app_acertou(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    feedback.registrar_correcao(_foto(), "improprio_para_consumo", "fresco")
    feedback.registrar_correcao(_foto("green"), "fresco", "fresco")
    linhas = [json.loads(x) for x in (feedback.pasta() / "correcoes.jsonl").read_text().splitlines()]
    assert [x["acertou"] for x in linhas] == [False, True]
    assert [x["rotulo_certo"] for x in linhas] == ["fresco", "fresco"]
    assert (feedback.pasta() / linhas[0]["imagem"]).suffix == ".jpg"
    assert not Image.open(feedback.pasta() / linhas[0]["imagem"]).getexif()


def test_o_retreino_le_o_que_o_app_grava(monkeypatch, tmp_path):
    from zerodesperdicio.mlops import retreino

    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    feedback.registrar_correcao(_foto(), "fresco", "estragado")
    assert [r for _, r in retreino.ler_correcoes(feedback.pasta())] == [1]


def test_gatilho_por_taxa_de_correcao_so_com_30_analises(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    for i in range(29):
        feedback.registrar_analise(f"h{i}", "fresco", 0.9, 1, 10.0)
    for i in range(7):
        feedback._anexar(feedback.pasta() / "correcoes.jsonl",
                         {"foto": f"h{i}", "acertou": False, "quando": "2026-12-07T10:00:00+00:00"})
    assert not feedback.situacao()["retreinar"]  # 29 análises: pouco para uma taxa
    feedback.registrar_analise("h29", "fresco", 0.9, 1, 10.0)
    s = feedback.situacao()
    assert s["retreinar"] and s["taxa_correcao_30"] == 7 / 30 and "30" in s["motivo"]


def test_gatilho_por_50_correcoes_novas_desde_o_ultimo_treino(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    for i in range(50):
        feedback._anexar(feedback.pasta() / "correcoes.jsonl",
                         {"foto": f"x{i}", "acertou": False, "quando": "2026-12-07T10:00:00+00:00"})
    assert feedback.situacao()["retreinar"]
    assert not feedback.situacao(treinado_em="2026-12-07T11:00:00+00:00")["retreinar"]


def test_arquivo_com_lixo_nao_quebra(monkeypatch, tmp_path):
    monkeypatch.setenv("ZD_HOME", str(tmp_path))
    feedback.pasta().mkdir(parents=True)
    (feedback.pasta() / "correcoes.jsonl").write_text("lixo\n[1]\n")
    s = feedback.situacao()
    assert s["correcoes"] == 0 and not s["retreinar"]
