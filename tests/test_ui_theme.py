"""Tema da interface (ADR 0012): paleta fixa, contraste mínimo e config.toml coerente."""
import tomllib
from pathlib import Path

import pytest

from zerodesperdicio import ui_theme

REPO = Path(__file__).resolve().parents[1]


def test_paleta_pedida_pelo_grupo():
    assert list(ui_theme.PALETA.values()) == ["#1E4D32", "#2E6B47", "#F3F7F3", "#FCFEFC"]


def test_contraste_conhecido():
    assert ui_theme.contraste("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert ui_theme.contraste(ui_theme.VERDE_ESCURO, ui_theme.FUNDO) == pytest.approx(8.97, abs=0.01)


@pytest.mark.parametrize("texto,fundo", ui_theme.PARES_DE_TEXTO)
def test_pares_de_texto_passam_no_aa(texto, fundo):
    assert ui_theme.contraste(texto, fundo) >= 4.5


@pytest.mark.parametrize("secao", list(ui_theme.ACENTOS))
def test_titulo_da_faixa_passa_no_limite_de_texto_grande(secao):
    cor, sobre = ui_theme.ACENTOS[secao]
    assert ui_theme.contraste(sobre, cor) >= 3.0


def test_cada_secao_tem_titulo_e_destaque():
    assert set(ui_theme.ACENTOS) == set(ui_theme.TITULOS)


def test_visual_minimalista_sem_degrade_nem_sombra():
    css = ui_theme.css()
    assert "gradient" not in css
    assert "box-shadow: 0" not in css and "box-shadow:0" not in css


def test_so_ha_verde_e_branco_claro():
    # o destaque é o mesmo verde em todas as seções; o texto sobre ele é branco claro
    assert set(ui_theme.ACENTOS.values()) == {(ui_theme.VERDE, ui_theme.PAPEL)}
    assert ui_theme.VERDE in ui_theme.css_acento("despensa")


def test_config_toml_usa_a_paleta():
    tema = tomllib.loads((REPO / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert tema["base"] == "light"
    assert tema["primaryColor"].upper() == ui_theme.VERDE_ESCURO
    assert tema["backgroundColor"].upper() == ui_theme.FUNDO
    assert tema["textColor"].upper() == ui_theme.VERDE_ESCURO


def test_css_so_usa_cores_da_paleta():
    import re

    usadas = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", ui_theme.css())}
    permitidas = {c.upper() for c in ui_theme.PALETA.values()}
    assert usadas <= permitidas


def test_css_nao_depende_de_classes_emotion():
    assert "emotion" not in ui_theme.css()


# ---------------------------------------------------------------- pote da despensa
def _entrada(nome, qtd="", dias=2, alerta=""):
    from datetime import date, timedelta

    from zerodesperdicio.pantry import PantryItem, assess

    item = PantryItem(nome, qtd, date.today() + timedelta(days=dias))
    if alerta:
        item.alerta = alerta
    return assess([item], date.today())[0]


def test_pote_escapa_html_do_usuario():
    from zerodesperdicio.ui_components import pote_html

    html = pote_html(_entrada("<img src=x onerror=alert(1)>", "R$ 5 & <b>"))
    assert "<img" not in html and "<b>" not in html
    assert "&lt;img" in html and "&amp;" in html


@pytest.mark.parametrize("dias,esperado", [(-1, "vencido"), (0, "vence hoje"), (1, "vence em 1 dia"),
                                            (3, "vence em 3 dias")])
def test_texto_do_prazo_igual_ao_da_lista_antiga(dias, esperado):
    from zerodesperdicio.ui_components import texto_prazo

    assert texto_prazo(_entrada("leite", dias=dias)) == esperado


def test_pote_mostra_alerta_da_camera_e_chave_leva_o_status():
    from zerodesperdicio.ui_components import chave_pote, pote_html

    e = _entrada("tomate", "3 un", dias=0, alerta="mole")
    assert "📷 mole" in pote_html(e)
    assert "🔴" not in pote_html(e)
    assert chave_pote(e, 4) == "pote_today_4"
