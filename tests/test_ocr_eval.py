"""Testes da avaliação comparativa de OCR para leitura de validade (tudo offline)."""
from __future__ import annotations

import json
import sys
import types
from datetime import date
from pathlib import Path

import pytest

from zerodesperdicio.camera_support import _preparar_imagem_claude, ocr_texto
from zerodesperdicio.vision.ocr_eval import avaliar_motor, carregar_gabarito, comparar_motores


def test_ocr_texto_claude_mockado(monkeypatch):
    chamadas = []

    class FakeMessages:
        def create(self, **kwargs):
            chamadas.append(kwargs)
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text="FAB 01/11/2026\nVAL 15/12/2026")]
            )

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.api_key = "sk-ant-fake"
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeAnthropic))
    texto, motor = ocr_texto(b"\x89PNG\r\n\x1a\nfakepng", motor="claude")
    assert motor == "Claude"
    assert "VAL 15/12/2026" in texto
    assert chamadas[0]["max_tokens"] == 16000
    assert chamadas[0]["output_config"] == {"effort": "low"}
    assert chamadas[0]["messages"][0]["content"][0]["source"]["media_type"] == "image/png"


def test_preparar_imagem_claude_reduz_imagem_acima_do_limite():
    import base64
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2400, 1800), color=(120, 180, 90)).save(buf, format="PNG")
    original = buf.getvalue()
    reduzida = _preparar_imagem_claude(original, max_b64_bytes=8000)
    assert len(base64.standard_b64encode(reduzida)) <= 8000


def test_carregar_gabarito_json_e_csv(tmp_path):
    j = tmp_path / "gabarito.json"
    j.write_text(json.dumps([
        {"arquivo": "a.jpg", "validade": "2027-06-30"},
        {"arquivo": "b.jpg", "validade": "15/12/2026", "observacao": "teste"},
    ]), encoding="utf-8")
    itens_json = carregar_gabarito(j)
    assert [i.validade for i in itens_json] == [date(2027, 6, 30), date(2026, 12, 15)]

    c = tmp_path / "gabarito.csv"
    c.write_text("arquivo,validade,observacao\na.jpg,2027-06-30,\nb.jpg,15/12/2026,ok\n", encoding="utf-8")
    itens_csv = carregar_gabarito(c)
    assert itens_csv == [
        itens_json[0],
        type(itens_json[1])("b.jpg", date(2026, 12, 15), "ok"),
    ]


def test_comparar_motores_calcula_acerto_exato_e_ranking(tmp_path):
    imgs = tmp_path / "imagens"
    imgs.mkdir()
    (imgs / "f1.jpg").write_bytes(b"img1")
    (imgs / "f2.jpg").write_bytes(b"img2")

    gab = tmp_path / "gabarito.json"
    gab.write_text(json.dumps([
        {"arquivo": "f1.jpg", "validade": "2027-06-30"},
        {"arquivo": "f2.jpg", "validade": "2026-12-15"},
    ]), encoding="utf-8")

    respostas = {
        ("rapidocr", b"img1"): ("FAB 01/06/2026\nVAL 06/2027", "RapidOCR"),
        ("rapidocr", b"img2"): ("LOTE 123\nVAL 15/12/2026", "RapidOCR"),
        ("tesseract", b"img1"): ("VAL 06/2027", "Tesseract"),
        ("tesseract", b"img2"): (None, "Tesseract"),
        ("claude", b"img1"): ("VAL 01/01/2029", "Claude"),
        ("claude", b"img2"): ("VAL 15/12/2026", "Claude"),
    }

    saida = tmp_path / "out" / "relatorio.json"
    rel = comparar_motores(
        ("rapidocr", "tesseract", "claude"),
        gab,
        imgs,
        output_path=saida,
        ocr_fn=lambda img, m: respostas[(m, img)],
    )

    assert rel["melhor_motor"] == "rapidocr"
    assert rel["motores"]["rapidocr"]["acerto_exato"] == 1.0
    assert rel["motores"]["tesseract"]["sem_leitura"] == 1
    assert rel["motores"]["claude"]["erros"] == 1
    assert saida.is_file()
    salvo = json.loads(saida.read_text(encoding="utf-8"))
    assert salvo["melhor_motor"] == "rapidocr"


def test_avaliar_motor_imagem_ausente_falha_claro(tmp_path):
    gab = tmp_path / "gabarito.json"
    gab.write_text(json.dumps([{"arquivo": "nao_existe.jpg", "validade": "2027-01-01"}]), encoding="utf-8")
    itens = carregar_gabarito(gab)
    with pytest.raises(FileNotFoundError):
        avaliar_motor("rapidocr", itens, tmp_path)


def test_comparar_motores_deixa_motor_indisponivel_fora_do_ranking(tmp_path):
    imgs = tmp_path / "imagens"
    imgs.mkdir()
    (imgs / "sem_data.jpg").write_bytes(b"img_sem_data")

    gab = tmp_path / "gabarito.json"
    gab.write_text(json.dumps([{"arquivo": "sem_data.jpg", "validade": None}]), encoding="utf-8")

    respostas = {
        ("rapidocr", b"img_sem_data"): ("Biscoito 140g", "RapidOCR"),
        ("claude", b"img_sem_data"): (None, "Claude (sem credencial)"),
    }
    rel = comparar_motores(
        ("rapidocr", "claude"),
        gab,
        imgs,
        ocr_fn=lambda img, m: respostas[(m, img)],
    )

    assert [r["motor"] for r in rel["ranking"]] == ["rapidocr"]
    assert rel["melhor_motor"] == "rapidocr"
    assert rel["nao_avaliados"] == [{"motor": "claude", "motivo": "Claude (sem credencial)"}]
    assert rel["motores"]["claude"]["avaliado"] is False
    assert rel["motores"]["claude"]["acerto_exato"] is None
