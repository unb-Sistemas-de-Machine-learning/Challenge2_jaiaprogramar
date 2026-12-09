"""Aba Câmera do app: abre com os dois modos e o aviso de segurança."""
import io

from PIL import Image
from streamlit.testing.v1 import AppTest

from zerodesperdicio import camera_ui


def _app_camera():
    from zerodesperdicio.camera_ui import render_camera_tab
    from zerodesperdicio.pantry import PantryState

    render_camera_tab(None, PantryState(), lambda: None)


def test_aba_camera_abre_com_os_dois_modos_e_o_aviso_de_seguranca():
    at = AppTest.from_function(_app_camera, default_timeout=30).run()
    assert not at.exception
    assert list(at.radio(key="cam_modo").options) == ["Fruta ou hortaliça", "Produto industrializado"]
    assert any("não garante" in c.value for c in at.caption)
    at.radio(key="cam_modo").set_value("Produto industrializado").run()
    assert not at.exception


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return buf.getvalue()


def _app_com_resultado_improprio():
    from datetime import date
    from types import SimpleNamespace

    import streamlit as st

    from zerodesperdicio.camera_ui import render_camera_tab
    from zerodesperdicio.pantry import PantryState

    class Orch:
        def analisar_foto(self, foto, nome, hoje):
            res = SimpleNamespace(status="improprio_para_consumo", alerta="x", confianca=0.9,
                                  data_estimada=date(2027, 1, 1), precisa_revisao_humana=False,
                                  apto_para_consumo=False, sobe_prioridade=True)
            return res, []

    pantry = st.session_state.setdefault("p", PantryState())
    render_camera_tab(Orch(), pantry, lambda: None)


def test_arquivo_que_nao_e_imagem_avisa_sem_derrubar_o_app(monkeypatch):
    monkeypatch.setattr(camera_ui, "_foto", lambda: b"isto nao e imagem")
    at = AppTest.from_function(_app_camera, default_timeout=30).run()
    assert not at.exception
    assert any("imagem" in e.value for e in at.error)


def test_descarte_conta_uma_vez_por_foto_e_avisa_que_a_foto_pode_errar(monkeypatch):
    foto = _png()
    monkeypatch.setattr(camera_ui, "_foto", lambda: foto)
    at = AppTest.from_function(_app_com_resultado_improprio, default_timeout=30).run()
    at.text_input(key="cam_nome").set_value("tomate").run()
    at.button(key="cam_analisar").click().run()
    assert any("pode errar" in c.value for c in at.caption)
    at.button(key="cam_descartar").click().run()
    assert not at.exception
    assert at.session_state.p.discarded == 1
    assert not [b for b in at.button if b.key == "cam_descartar"]


def test_a_camera_so_liga_quando_a_pessoa_escolhe():
    at = AppTest.from_function(_app_camera, default_timeout=30).run()
    assert at.radio(key="cam_origem").value == "Enviar arquivo"
    assert not at.get("camera_input")


def test_a_pessoa_corrige_a_analise_uma_vez_e_ela_fica_registrada(monkeypatch):
    from zerodesperdicio import feedback

    foto = _png()
    monkeypatch.setattr(camera_ui, "_foto", lambda: foto)
    at = AppTest.from_function(_app_com_resultado_improprio, default_timeout=30).run()
    at.text_input(key="cam_nome").set_value("tomate").run()
    at.button(key="cam_analisar").click().run()
    at.button(key="cam_fb_fresco").click().run()
    assert not at.exception
    assert not [b for b in at.button if b.key == "cam_fb_fresco"]
    s = feedback.situacao()
    assert (s["analises"], s["erradas"]) == (1, 1)


def test_a_camera_nao_mostra_nome_de_modelo_ao_visitante(monkeypatch):
    foto = _png()
    monkeypatch.setattr(camera_ui, "_foto", lambda: foto)
    at = AppTest.from_function(_app_com_resultado_improprio, default_timeout=30).run()
    at.text_input(key="cam_nome").set_value("tomate").run()
    at.button(key="cam_analisar").click().run()
    assert [m.label for m in at.metric] == ["Certeza da análise", "Consumir até (estimativa)"]
    assert not [e for e in at.expander if "Rastro" in e.label]
    assert not [c for c in at.caption if "data/feedback" in c.value or "zd-" in c.value]
