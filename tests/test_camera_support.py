"""Foto de hortifrúti -> despensa e leitura de texto da embalagem. Tudo offline."""
import sys
from datetime import date, timedelta

from PIL import Image

from test_vision import StubClassifierService
from zerodesperdicio.camera_support import aplicar_foto_na_despensa, ocr_texto
from zerodesperdicio.pantry import PantryItem, assess
from zerodesperdicio.vision.agent import VisionAgent

HOJE = date(2026, 12, 5)
IMG = Image.new("RGB", (16, 16), color=(120, 120, 120))


def _res(prob, nome="tomate"):
    return VisionAgent(StubClassifierService(prob)).analyze_image(IMG, nome, HOJE)


def test_item_novo_urgente_entra_com_data_de_amanha_e_alerta():
    itens: list[PantryItem] = []
    acao, item = aplicar_foto_na_despensa(itens, "tomate", _res(0.60), "3 unidades")
    assert acao == "adicionado"
    assert itens == [item]
    assert item.expires_on == HOJE + timedelta(days=1)
    assert item.quantity == "3 unidades"
    assert "urgente" in item.alerta


def test_item_existente_urgente_tem_a_data_antecipada():
    itens = [PantryItem("tomate", "3 unidades", HOJE + timedelta(days=6))]
    acao, item = aplicar_foto_na_despensa(itens, "Tomates", _res(0.60))
    assert acao == "prioridade_aumentada"
    assert len(itens) == 1
    assert item.expires_on == HOJE + timedelta(days=1)
    assert item.quantity == "3 unidades"  # não perde o que já estava cadastrado
    antes = assess([PantryItem("tomate", "", HOJE + timedelta(days=6))], HOJE)[0].urgency
    assert assess(itens, HOJE)[0].urgency > antes  # a prioridade realmente sobe


def test_foto_de_fresco_nunca_estende_a_validade_de_item_existente():
    itens = [PantryItem("tomate", "", HOJE + timedelta(days=1))]
    acao, item = aplicar_foto_na_despensa(itens, "tomate", _res(0.05))
    assert acao == "sem_mudanca"
    assert item.expires_on == HOJE + timedelta(days=1)


def test_foto_de_fresco_item_novo_entra_com_estimativa_de_5_dias():
    itens: list[PantryItem] = []
    acao, item = aplicar_foto_na_despensa(itens, "maçã", _res(0.05, "maçã"))
    assert acao == "adicionado" and item.expires_on == HOJE + timedelta(days=5)


def test_improprio_nao_entra_na_despensa():
    itens = [PantryItem("leite", "1 l", HOJE)]
    acao, item = aplicar_foto_na_despensa(itens, "morango", _res(0.90, "morango"))
    assert (acao, item) == ("improprio", None)
    assert [i.name for i in itens] == ["leite"]


def test_aplicar_duas_vezes_nao_duplica():
    itens: list[PantryItem] = []
    aplicar_foto_na_despensa(itens, "tomate", _res(0.60))
    acao, _ = aplicar_foto_na_despensa(itens, "tomate", _res(0.60))
    assert len(itens) == 1 and acao == "sem_mudanca"


def test_ocr_sem_motor_instalado_devolve_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    texto, motor = ocr_texto(b"qualquer")
    assert texto is None and "nenhum" in motor


def test_motor_de_ocr_que_quebra_nao_derruba_a_tela(monkeypatch):
    import sys
    import types

    class Quebrado:
        def __call__(self, imagem):
            raise RuntimeError("falha interna do motor")

    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", types.SimpleNamespace(RapidOCR=Quebrado))
    monkeypatch.setenv("ZD_OCR", "rapidocr")
    from zerodesperdicio.camera_support import ocr_texto

    texto, motor = ocr_texto(b"x")
    assert texto is None and "RapidOCR" in motor


def test_ocr_tenta_rotacao_quando_original_nao_tem_data(monkeypatch):
    import io
    import types
    from zerodesperdicio.camera_support import ocr_texto

    buf = io.BytesIO()
    Image.new("RGB", (20, 10), color=(255, 255, 255)).save(buf, format="PNG")
    chamadas = []

    class Rotacionado:
        def __call__(self, img_bytes):
            im = Image.open(io.BytesIO(img_bytes))
            chamadas.append(im.size)
            if im.size == (10, 20):  # após rotação de 90 graus
                return ([([[0, 0]], "VAL 10/10/2027", 0.99)], 0.0)
            return ([], 0.0)

    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", types.SimpleNamespace(RapidOCR=Rotacionado))
    texto, motor = ocr_texto(buf.getvalue(), motor="rapidocr")
    assert motor == "RapidOCR"
    assert "VAL 10/10/2027" in texto
    assert chamadas == [(20, 10), (10, 20)]
