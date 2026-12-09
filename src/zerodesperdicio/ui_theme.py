"""Tema da interface (ADR 0012): paleta, medida de contraste e CSS injetado no Streamlit.

Visual minimalista: fundo branco claro, texto verde-escuro, bordas finas, sem sombra e sem degradê. A única cor
de destaque é o verde (faixa do título e marca de itens urgentes); o resto da tela é branco claro.
O CSS usa as classes `.st-key-<chave>` (de `st.container(key=...)`) e `data-testid`/`role` do Streamlit,
nunca as classes `st-emotion-cache-*`, que mudam a cada versão.
"""
from __future__ import annotations

VERDE_ESCURO = "#1E4D32"  # texto, botão principal, seção ativa da barra
VERDE = "#2E6B47"         # cor de destaque (faixa do título, barra dos itens urgentes, gráficos)
FUNDO = "#F3F7F3"         # branco claro, fundo da página
PAPEL = "#FCFEFC"         # branco mais claro ainda, cartões e campos

PALETA = {"verde-escuro": VERDE_ESCURO, "verde": VERDE, "fundo": FUNDO, "papel": PAPEL}

# seção -> (cor de destaque, cor do texto sobre ela). Só há verde e branco, então o destaque é o mesmo em todas.
ACENTOS = {secao: (VERDE, PAPEL) for secao in
           ("inicio", "despensa", "perguntas", "camera", "rag", "dados", "monitor")}

TITULOS = {
    "inicio": "O que você quer fazer?",
    "despensa": "Despensa e sugestões",
    "perguntas": "Perguntas",
    "camera": "Câmera",
    "rag": "LLM × RAG",
    "dados": "Dados e métricas",
    "monitor": "Monitoramento",
}


def _luminancia(hex_cor: str) -> float:
    h = hex_cor.lstrip("#")
    canais = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in canais]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contraste(a: str, b: str) -> float:
    """Razão de contraste WCAG entre duas cores `#RRGGBB` (de 1 a 21)."""
    claro, escuro = sorted((_luminancia(a), _luminancia(b)), reverse=True)
    return (claro + 0.05) / (escuro + 0.05)


# Texto comum (14 a 16px): 4,5 ou mais.
PARES_DE_TEXTO = [(VERDE_ESCURO, FUNDO), (VERDE_ESCURO, PAPEL), (PAPEL, VERDE_ESCURO), (PAPEL, VERDE)]

CSS_BASE = f"""
:root {{
  --zd-verde-escuro: {VERDE_ESCURO}; --zd-verde: {VERDE}; --zd-fundo: {FUNDO}; --zd-papel: {PAPEL};
  --zd-linha: rgba(30, 77, 50, .22); --zd-nav-h: 68px;
  --zd-acento: {VERDE}; --zd-sobre-acento: {PAPEL};
}}
.stApp {{ background: var(--zd-fundo); color: var(--zd-verde-escuro); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
.stMainBlockContainer {{
  max-width: 1040px; padding: 3.5rem 1rem calc(var(--zd-nav-h) + 2rem + env(safe-area-inset-bottom, 0px));
}}
h1, h2, h3, h4 {{ color: var(--zd-verde-escuro); font-weight: 700; letter-spacing: -.01em; }}
[data-testid="stHeading"] h2, h2 {{ font-size: 1.1rem !important; padding: .25rem 0 !important; }}
[data-testid="stHeading"] h3, h3 {{ font-size: 1rem !important; }}
a, [data-testid="stMarkdownContainer"] a {{ color: var(--zd-verde-escuro) !important; text-underline-offset: 2px; }}
:focus-visible {{ outline: 2px solid var(--zd-verde-escuro) !important; outline-offset: 2px; }}

/* botões: retângulo arredondado fino; um estilo cheio (principal) e um só contorno */
[data-testid^="stBaseButton-"] {{
  min-height: 44px; border-radius: 10px; font-weight: 600; border: 1px solid var(--zd-verde-escuro); box-shadow: none;
}}
[data-testid="stBaseButton-primary"] {{ background: var(--zd-verde-escuro); color: var(--zd-fundo); }}
[data-testid="stBaseButton-primary"]:hover {{ background: var(--zd-verde-escuro); color: var(--zd-fundo); opacity: .9; }}
[data-testid="stBaseButton-secondary"] {{ background: transparent; color: var(--zd-verde-escuro); }}
[data-testid="stBaseButton-secondary"]:hover {{ background: var(--zd-papel); color: var(--zd-verde-escuro); border-color: var(--zd-verde-escuro); }}
[data-testid="stBaseButton-tertiary"] {{ border: 0; color: var(--zd-verde-escuro); }}
[data-testid^="stBaseButton-"][disabled] {{ opacity: .5; }}

/* campos: 16px evita o zoom automático do iOS */
input, textarea {{ font-size: 16px !important; color: var(--zd-verde-escuro) !important; }}
[data-testid="stTextInput"] input, [data-testid="stDateInput"] input {{ min-height: 44px; }}
[data-testid="stTextInput"] > div > div, [data-testid="stDateInput"] > div > div,
[data-testid="stSelectbox"] > div > div, [data-testid="stMultiSelect"] > div > div {{
  background: var(--zd-papel); border: 1px solid var(--zd-linha); border-radius: 10px;
}}
label, [data-testid="stWidgetLabel"] p {{ color: var(--zd-verde-escuro); font-weight: 600; font-size: .9rem; }}

/* cartões, alertas, métricas, expanders: superfície clara com linha fina */
[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid var(--zd-linha); border-left: 4px solid var(--zd-acento); overflow: hidden; }}
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{ background: var(--zd-papel) !important; }}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {{ color: var(--zd-verde-escuro) !important; }}
[data-testid="stMetric"] {{ background: var(--zd-papel); border: 1px solid var(--zd-linha); border-radius: 10px; padding: 10px 12px; }}
[data-testid="stMetricValue"] {{ color: var(--zd-verde-escuro); font-weight: 700; }}
[data-testid="stExpander"] details {{ background: var(--zd-papel); border: 1px solid var(--zd-linha); border-radius: 10px; }}
[data-testid="stCaptionContainer"] {{ color: var(--zd-verde-escuro); opacity: .8; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--zd-linha); border-radius: 10px; }}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {{ min-height: 44px; align-items: center; }}
[data-testid="stMarkdownContainer"] {{ overflow-wrap: anywhere; }}

/* faixa do título: a cor de destaque da seção */
.zd-faixa {{ background: var(--zd-acento); border-radius: 14px; padding: 18px 18px; margin: 4px 0 20px; }}
.zd-faixa h1 {{ color: var(--zd-sobre-acento); font-size: 1.6rem; line-height: 1.15; margin: 0; padding: 0; }}
"""

CSS_TOPO_NAV = """
.st-key-topo { flex-wrap: nowrap !important; justify-content: space-between; align-items: center; padding: 0 0 .5rem; }
.zd-marca { font-size: 1.05rem; font-weight: 700; letter-spacing: -.01em; color: var(--zd-verde-escuro); }
.st-key-topo [data-testid="stPopover"] button { min-height: 40px; padding: 0 12px; background: transparent; border: 1px solid var(--zd-linha); border-radius: 10px; color: var(--zd-verde-escuro); font-weight: 600; }

/* barra inferior: ícone em cima, rótulo embaixo; a seção ativa vira um bloco verde-escuro */
.st-key-nav {
  position: fixed !important; left: 0; right: 0; bottom: 0; z-index: 999; width: auto;
  flex-wrap: nowrap !important; justify-content: space-between; gap: 2px;
  background: var(--zd-papel); border-top: 1px solid var(--zd-linha);
  padding: 6px 8px calc(6px + env(safe-area-inset-bottom, 0px));
}
.st-key-nav > div { flex: 1 1 0; min-width: 0; }
.st-key-nav [data-testid^="stBaseButton-"] {
  width: 100%; min-height: 54px; padding: 4px 2px; border: 0; border-radius: 10px;
  background: transparent; color: var(--zd-verde-escuro); font-size: 12px; font-weight: 600;
}
.st-key-nav [data-testid^="stBaseButton-"] > div > span[data-has-shortcut] { display: flex; flex-direction: column; align-items: center; gap: 2px; }
.st-key-nav [data-testid^="stBaseButton-"] [data-testid="stIconMaterial"] { font-size: 24px; }
.st-key-nav [data-testid="stBaseButton-primary"] { background: var(--zd-verde-escuro); color: var(--zd-fundo); }
.st-key-nav [data-testid="stBaseButton-secondary"]:hover { background: var(--zd-fundo); }
.st-key-subnav { flex-wrap: nowrap !important; overflow-x: auto; padding: 0 0 8px; gap: 8px; }
.st-key-subnav [data-testid^="stBaseButton-"] { min-height: 40px; padding: 0 14px; font-size: 13px; white-space: nowrap; }
@media (min-width: 900px) {
  .st-key-nav {
    left: 50%; right: auto; transform: translateX(-50%); bottom: 16px; width: min(520px, calc(100% - 32px));
    border: 1px solid var(--zd-linha); border-radius: 14px;
  }
}
"""

CSS_INICIO = """
/* Início: grade de blocos simples, dois por linha no celular e três no desktop */
.st-key-inicio_grid { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.st-key-inicio_grid > div { min-width: 0; }
.st-key-inicio_grid [data-testid^="stBaseButton-"] {
  width: 100%; height: 104px; padding: 10px; background: var(--zd-papel); border: 1px solid var(--zd-linha);
  border-radius: 12px; font-size: .95rem; text-align: center;
}
.st-key-inicio_grid [data-testid^="stBaseButton-"] > div > span[data-has-shortcut] { display: flex; flex-direction: column; align-items: center; gap: 8px; }
.st-key-inicio_grid [data-testid^="stBaseButton-"] [data-testid="stIconMaterial"] { font-size: 28px; line-height: 1; }
.st-key-inicio_grid [data-testid^="stBaseButton-"]:hover { border-color: var(--zd-verde-escuro); background: var(--zd-papel); }
@media (min-width: 900px) { .st-key-inicio_grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
"""

CSS_DESPENSA = """
/* despensa: um cartão por alimento, dois por linha; item urgente leva uma barra na cor da seção */
.st-key-prateleira { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; padding-bottom: 8px; }
[class*="st-key-pote_"] {
  gap: 6px !important; background: var(--zd-papel); border: 1px solid var(--zd-linha); border-radius: 12px;
  padding: 12px; min-width: 0;
}
[class*="st-key-pote_expired_"], [class*="st-key-pote_today_"], [class*="st-key-pote_soon_"] { border-left: 4px solid var(--zd-acento); }
[class*="st-key-pote_expired_"] .zd-etiqueta { text-decoration: line-through; }
.zd-etiqueta { font-weight: 700; font-size: 1rem; line-height: 1.2; overflow-wrap: anywhere; }
.zd-qtd { font-size: .9rem; }
.zd-prazo { font-size: .8rem; opacity: .85; }
[class*="st-key-pote_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[class*="st-key-acoes_"] { flex-wrap: nowrap !important; gap: 6px !important; }
[class*="st-key-acoes_"] > div { flex: 1 1 0; min-width: 0; }
[class*="st-key-acoes_"] [data-testid^="stBaseButton-"] { min-height: 40px; padding: 0 4px; font-size: 13px; }
.st-key-acoes_despensa { gap: 8px !important; }
[class*="st-key-metricas_"] { flex-wrap: nowrap !important; gap: 8px !important; }
[class*="st-key-metricas_"] > div { flex: 1 1 0; min-width: 0; }
[class*="st-key-metricas_"] [data-testid="stMetricLabel"] { font-size: 12px; line-height: 1.15; }
[class*="st-key-metricas_"] [data-testid="stMetricValue"] { font-size: 1.25rem; }
"""

CSS_PARTES = [CSS_BASE, CSS_TOPO_NAV, CSS_INICIO, CSS_DESPENSA]


def css() -> str:
    return "\n".join(CSS_PARTES)


def css_acento(secao: str) -> str:
    cor, sobre = ACENTOS.get(secao, ACENTOS["inicio"])
    return f":root {{ --zd-acento: {cor}; --zd-sobre-acento: {sobre}; }}"


def faixa_html(secao: str) -> str:
    return f'<div class="zd-faixa"><h1>{TITULOS.get(secao, "")}</h1></div>'


def aplicar_tema() -> None:
    """Injeta o CSS uma vez por execução do script (Streamlit redesenha a página a cada interação)."""
    import streamlit as st

    st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)


def aplicar_secao(secao: str) -> None:
    """Pinta a cor de destaque da seção e desenha a faixa do título."""
    import streamlit as st

    st.markdown(f"<style>{css_acento(secao)}</style>" + faixa_html(secao), unsafe_allow_html=True)
