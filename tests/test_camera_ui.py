"""Aba Câmera do app: abre com os dois modos e o aviso de segurança."""
from streamlit.testing.v1 import AppTest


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
