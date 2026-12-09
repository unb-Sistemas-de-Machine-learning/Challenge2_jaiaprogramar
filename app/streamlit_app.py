"""ZeroDesperdício — assistente culinário e de gestão da despensa.

Rodar:  make app   (ou  .venv/bin/streamlit run app/streamlit_app.py)
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from zerodesperdicio import config
from zerodesperdicio.agents import DataNotReady, Request, alert_question
from zerodesperdicio import feedback, telemetry
from zerodesperdicio.app_support import (
    RESTART_NOTE,
    build_orchestrator,
    panel_eval,
    production_message,
    registry_overview,
)
from zerodesperdicio.camera_ui import render_camera_tab
from zerodesperdicio.index import read_manifest
from zerodesperdicio.ingredient_rules import STAPLES
from zerodesperdicio.mlops import documentos, frescor
from zerodesperdicio.pantry import ExpiryStatus, PantryItem, PantryState, PantryStore, assess
from zerodesperdicio.textutil import md_escape

CHART_COLOR = "#3D8B5E"
RESTRICTION_OPTIONS = ["lactose", "glúten", "frutos do mar", "carne", "amendoim", "ovo"]

st.set_page_config(page_title="ZeroDesperdício", layout="wide")

CUSTOM_CSS = """
<style>
    :root {
        --zd-bg: #F6F8F7;
        --zd-surface: #FFFFFF;
        --zd-green: #2E6B47;
        --zd-green-light: #3D8B5E;
        --zd-green-soft: #ECFDF3;
        --zd-border: #D1E7DA;
        --zd-text: #1F2937;
    }

    .stApp {
        background-color: #F6F8F7;
        color: #1F2937;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
    }

    .block-container {
        padding-top: 4.25rem;
        padding-bottom: 6.25rem;
        max-width: 1160px;
    }

    /* Banner principal branco e verde */
    .zd-hero {
        background: linear-gradient(135deg, #2E6B47 0%, #3D8B5E 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 18px;
        border-bottom: 5px solid #A7F3D0;
        margin-top: 0.25rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 6px 18px rgba(46, 107, 71, 0.16);
    }
    .zd-hero h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .zd-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        line-height: 1.45;
        color: rgba(255, 255, 255, 0.92);
    }

    /* Chips de resumo da despensa */
    .zd-stats-row {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 0.55rem;
        margin: 0.6rem 0 1rem 0;
    }
    .zd-stat-chip {
        background: #FFFFFF;
        border: 2px solid #D1E7DA;
        border-radius: 14px;
        padding: 0.5rem 0.75rem;
        font-size: 0.84rem;
        color: #374151;
        text-align: center;
        box-shadow: 0 2px 0 #D1E7DA;
    }
    .zd-stat-chip strong {
        display: block;
        font-size: 1.15rem;
        color: #2E6B47;
        font-weight: 800;
    }

    /* Badges de validade */
    .zd-badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        line-height: 1.35;
        vertical-align: middle;
        margin-right: 0.35rem;
    }
    .zd-badge-expired { background: #FDECEC; color: #B42318; border: 1px solid #FECDCA; }
    .zd-badge-today   { background: #FEF3F2; color: #D92D20; border: 1px solid #FECDCA; }
    .zd-badge-soon    { background: #FEF0C7; color: #B54708; border: 1px solid #FEDF89; }
    .zd-badge-ok      { background: #ECFDF3; color: #027A48; border: 1px solid #ABEFC6; }
    .zd-badge-unknown { background: #F2F4F7; color: #475467; border: 1px solid #E4E7EC; }

    .zd-item-name {
        font-weight: 800;
        color: #1F2937;
        font-size: 1rem;
        word-break: break-word;
    }
    .zd-item-qty {
        font-weight: 600;
        color: #2E6B47;
        font-size: 0.88rem;
    }
    .zd-item-meta {
        color: #4B5563;
        font-size: 0.82rem;
        margin-top: 0.25rem;
        margin-bottom: 0.45rem;
    }

    /* Cards de receita */
    .zd-recipe-title {
        font-size: 1.12rem;
        font-weight: 800;
        color: #111827;
        margin: 0;
    }
    .zd-match-wrap {
        text-align: right;
    }
    .zd-match-pill {
        display: inline-block;
        background: #ECFDF3;
        color: #027A48;
        border: 1px solid #ABEFC6;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 800;
        white-space: nowrap;
    }

    /* Prateleiras e containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 16px;
        border: 2px solid #D1E7DA;
        box-shadow: 0 3px 0 rgba(46, 107, 71, 0.10);
    }

    /* Botões estilo fast-food: grandes, arredondados e táteis */
    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 14px !important;
        font-weight: 700 !important;
        min-height: 2.7rem !important;
        border: 2px solid #2E6B47 !important;
        background-color: #FFFFFF !important;
        color: #2E6B47 !important;
        box-shadow: 0 3px 0 #1F4E32 !important;
        transition: transform 0.08s ease, box-shadow 0.08s ease !important;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #ECFDF3 !important;
        color: #1F4E32 !important;
        border-color: #1F4E32 !important;
        box-shadow: 0 3px 0 #143622 !important;
    }
    .stButton > button:active,
    .stFormSubmitButton > button:active {
        transform: translateY(2px) !important;
        box-shadow: 0 1px 0 #143622 !important;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background-color: #2E6B47 !important;
        color: #FFFFFF !important;
        border: 2px solid #1F4E32 !important;
        box-shadow: 0 3px 0 #143622 !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #3D8B5E !important;
        color: #FFFFFF !important;
    }

    /* Barra de progresso com cor verde */
    div[data-testid="stProgress"] > div > div > div > div {
        background-color: #2E6B47 !important;
    }

    /* Barra de navegação fixa inferior (Home Bar) */
    div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) {
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        right: 0 !important;
        z-index: 999 !important;
        background: #FFFFFF !important;
        border-top: 3px solid #2E6B47 !important;
        padding: 0.45rem 0.75rem 0.55rem 0.75rem !important;
        box-shadow: 0 -4px 18px rgba(31, 41, 55, 0.12) !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) div[data-testid="stHorizontalBlock"] {
        max-width: 1120px !important;
        margin: 0 auto !important;
        gap: 0.4rem !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        scrollbar-width: none !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) div[data-testid="stColumn"] {
        min-width: 96px !important;
        flex: 1 1 0 !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) .stButton > button {
        min-height: 2.5rem !important;
        padding: 0.25rem 0.45rem !important;
        font-size: 0.84rem !important;
        border-radius: 12px !important;
        border: 2px solid #D1E7DA !important;
        background-color: #F6F8F7 !important;
        color: #2E6B47 !important;
        box-shadow: none !important;
        white-space: nowrap !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) .stButton > button[kind="primary"] {
        background-color: #2E6B47 !important;
        color: #FFFFFF !important;
        border-color: #1F4E32 !important;
        box-shadow: 0 2px 0 #143622 !important;
    }

    /* Mobile-first ajustes finos */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 3.75rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
            padding-bottom: 5.75rem;
        }
        .zd-hero {
            padding: 1rem 1.1rem;
            border-radius: 14px;
            margin-bottom: 0.9rem;
        }
        .zd-hero h1 {
            font-size: 1.45rem;
        }
        .zd-hero p {
            font-size: 0.88rem;
        }
        .zd-match-wrap {
            text-align: left;
            margin-top: 0.3rem;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .zd-bottom-nav-marker) .stButton > button {
            font-size: 0.78rem !important;
            padding: 0.25rem 0.35rem !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BADGE_CLASS = {
    ExpiryStatus.EXPIRED: "zd-badge-expired",
    ExpiryStatus.TODAY: "zd-badge-today",
    ExpiryStatus.SOON: "zd-badge-soon",
    ExpiryStatus.OK: "zd-badge-ok",
    ExpiryStatus.UNKNOWN: "zd-badge-unknown",
}


def status_badge(status: ExpiryStatus, label: str) -> str:
    cls = BADGE_CLASS[status]
    return f'<span class="zd-badge {cls}">{md_escape(label)}</span>'


@st.cache_resource(show_spinner="Preparando suas receitas e assistente…")
def get_orchestrator(root: str):
    return build_orchestrator()


def example_items(today: date) -> list[PantryItem]:
    return [
        PantryItem("ovos", "6 unidades", today),
        PantryItem("espinafre", "1 maço", today + timedelta(days=1)),
        PantryItem("tomate", "3 unidades", today + timedelta(days=2)),
        PantryItem("banana", "5 unidades", today + timedelta(days=3)),
        PantryItem("leite", "1 litro", today + timedelta(days=6)),
        PantryItem("queijo", "200 g"),
        PantryItem("iogurte", "1 pote", today - timedelta(days=1)),
    ]


# ------------------------------------------------------------------ estado
store = PantryStore(config.pantry_file())
if "pantry" not in st.session_state:
    state, warning = store.load()
    st.session_state.pantry = state
    st.session_state.pantry_warning = warning
pantry: PantryState = st.session_state.pantry

if "active_nav" not in st.session_state:
    st.session_state.active_nav = "Despensa e sugestões"


def save():
    store.save(st.session_state.pantry)


st.markdown(
    """
    <div class="zd-hero">
        <h1>ZeroDesperdício</h1>
        <p>Organize sua despensa, acompanhe validades e descubra receitas com o que você já tem em casa.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    orch, prod_info = get_orchestrator(str(config.root()))
except DataNotReady as exc:
    st.error(f"**Os dados do aplicativo ainda não foram preparados.** {exc}")
    st.markdown("Execute os comandos abaixo na pasta do projeto e recarregue a página:")
    st.code(
        "make setup\n"
        ".venv/bin/python -I -m zerodesperdicio.pipeline fetch\n"
        ".venv/bin/python -I -m zerodesperdicio.pipeline build\n"
        ".venv/bin/python -I -m zerodesperdicio.index build",
        language="bash",
    )
    st.stop()


@st.cache_resource(show_spinner=False)
def get_vision_model(root: str):
    return frescor.modelo_de_producao()


vision_model = get_vision_model(str(config.root()))
orch.vision_model_path, orch.vision_version = vision_model.caminho, vision_model.versao
orch.vision_notice = vision_model.aviso


@st.cache_resource(show_spinner=False)
def get_docs_config(root: str):
    return documentos.config_de_producao()


docs_config = get_docs_config(str(config.root()))
orch.docs_weights, orch.docs_k = docs_config.pesos, docs_config.k

data_manifest = json.loads(config.manifest_path().read_text(encoding="utf-8"))
index_manifest = read_manifest(config.index_dir()) or {}

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.subheader("Preferências")
    top_n = st.slider("Quantidade de sugestões", 3, 10, 5)
    assume_staples = st.checkbox(
        "Considerar itens básicos em casa (água, sal, açúcar, óleo e pimenta)",
        value=True,
    )
    st.divider()
    advanced_mode = st.toggle(
        "Modo avançado (opções técnicas)",
        value=False,
        key="advanced_mode",
        help="Ativa as telas de LLM × RAG, Dados e métricas, Monitoramento e detalhes técnicos.",
    )
    if advanced_mode:
        st.divider()
        st.subheader("Estado do sistema")
        st.markdown(f"**Base:** {len(orch.recipes):,} receitas".replace(",", "."))
        st.caption(f"{data_manifest['source']} · {data_manifest['license']}")
        st.markdown(f"**Índice:** {index_manifest.get('count', 0):,} vetores".replace(",", "."))
        st.caption(index_manifest.get("model", ""))
        if orch.llm is not None:
            st.markdown(f"**LLM:** ligado ({orch.llm.name})")
        else:
            st.markdown("**LLM:** desligado — explicação por regras")
            st.caption("Para ligar: copie `.env.example` para `.env` e preencha `ANTHROPIC_API_KEY`.")
    st.divider()
    st.caption(
        "Aviso importante: as sugestões e estimativas são apenas um apoio. "
        "Sempre confira aparência, cheiro e validade antes de consumir qualquer alimento."
    )

NAV_USER = [
    ("Despensa e sugestões", "Despensa"),
    ("Perguntas", "Perguntas"),
    ("Câmera", "Câmera"),
]
NAV_ADVANCED = [
    ("LLM × RAG", "LLM × RAG"),
    ("Dados e métricas", "Dados"),
    ("Monitoramento", "Monitor"),
]
nav_items = NAV_USER + (NAV_ADVANCED if advanced_mode else [])
valid_nav_keys = [k for k, _ in nav_items]
if st.session_state.active_nav not in valid_nav_keys:
    st.session_state.active_nav = "Despensa e sugestões"


def pct(v):
    return "—" if v is None else f"{v:.0%}"


def at_risk_items(entries) -> list[str]:
    """Itens com alerta de frescor (foto) ou que vencem hoje/em breve."""
    out = []
    for e in entries:
        if getattr(e.item, "alerta", "") or e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON):
            if e.item.name not in out:
                out.append(e.item.name)
    return out


def show_ask(ans_res) -> None:
    if advanced_mode:
        r = ans_res.route
        st.caption(
            f"Roteador: **{' + '.join(r.bases)}** — {r.reason}"
            + (f" · alimentos: {', '.join(r.foods)}" if r.foods else "")
        )
    if ans_res.docs_warning:
        st.info("Algumas cartilhas de conservação não estão disponíveis no momento; respondendo com as receitas.")
    a = ans_res.answer
    with st.container(border=True):
        if advanced_mode:
            st.caption("Redigida pelo LLM" if a.source == "llm" else "Resposta por regras")
        st.markdown(a.text)
        if advanced_mode and a.error:
            st.caption(a.error)
    if ans_res.hits:
        st.markdown("**Fontes consultadas**")
        for i, h in enumerate(ans_res.hits, start=1):
            titulo = h.chunk.heading or "Trecho consultado"
            mark = " · citado" if (advanced_mode and h in a.cited) else ""
            prefix = f"[D{i}] " if advanced_mode else ""
            with st.expander(f"{prefix}{h.citation} — {titulo}{mark}"):
                st.markdown(md_escape(h.chunk.text))
    if ans_res.suggestions:
        st.markdown("**Receitas relacionadas**")
        for i, s_ in enumerate(ans_res.suggestions, start=1):
            falta = ", ".join(md_escape(x) for x in s_.missing) or "você já tem tudo"
            prefix = f"[R{i}] " if advanced_mode else "- "
            st.markdown(f"{prefix}[{md_escape(s_.recipe.title)}]({s_.recipe.url}) — falta: {falta}")
    if advanced_mode:
        with st.expander("Como os agentes chegaram aqui (rastro)"):
            st.dataframe(
                pd.DataFrame(
                    [{"agente": t.agent, "ação": t.action, "detalhe": t.detail, "ms": round(t.ms, 1)}
                     for t in ans_res.trace]
                ),
                hide_index=True,
                use_container_width=True,
            )


def render_pantry_section() -> None:
    if st.session_state.get("pantry_warning"):
        st.warning(st.session_state.pantry_warning)
    today = date.today()
    left, right = st.columns([6, 6], gap="large")

    with left:
        st.subheader("Minha despensa")
        with st.form("add_item", clear_on_submit=True):
            c1, c2 = st.columns([3, 2])
            name = c1.text_input("Alimento", placeholder="ex.: tomate")
            qty = c2.text_input("Quantidade", placeholder="ex.: 3 unidades")
            exp = st.date_input("Validade (opcional)", value=None, format="DD/MM/YYYY")
            if st.form_submit_button("Adicionar à despensa", type="primary", use_container_width=True):
                if name.strip():
                    pantry.items.append(PantryItem(name.strip(), qty.strip(), exp))
                    save()
                else:
                    st.warning("Escreva o nome do alimento.")

        b1, b2 = st.columns(2, gap="small")
        if b1.button("Carregar exemplo", key="load_example", use_container_width=True):
            pantry.items = example_items(today)
            save()
        if b2.button("Limpar despensa", key="clear", use_container_width=True):
            pantry.items = []
            save()

        entries = assess(pantry.items, today)
        urgent_count = sum(1 for e in entries if e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON))
        if entries or pantry.used or pantry.discarded:
            chips = [f'<div class="zd-stat-chip"><strong>{len(entries)}</strong>Na despensa</div>']
            if urgent_count:
                chips.append(f'<div class="zd-stat-chip"><strong>{urgent_count}</strong>Usar logo</div>')
            if pantry.used:
                chips.append(f'<div class="zd-stat-chip"><strong>{pantry.used}</strong>Aproveitados</div>')
            if pantry.discarded:
                chips.append(f'<div class="zd-stat-chip"><strong>{pantry.discarded}</strong>Descartados</div>')
            st.markdown(f'<div class="zd-stats-row">{"".join(chips)}</div>', unsafe_allow_html=True)

        if not entries:
            st.info("Sua despensa está vazia. Adicione alimentos acima ou toque em **Carregar exemplo**.")

        # Grid de prateleira da despensa brasileira (2 colunas no desktop, empilhado no mobile)
        for start in range(0, len(entries), 2):
            grid_cols = st.columns(2, gap="small")
            for offset in range(2):
                i = start + offset
                if i >= len(entries):
                    continue
                e = entries[i]
                with grid_cols[offset]:
                    with st.container(border=True):
                        plural = "" if e.days_left == 1 else "s"
                        when = (
                            e.status.value
                            if e.days_left is None or e.days_left <= 0
                            else f"vence em {e.days_left} dia{plural}"
                        )
                        qty_txt = f' <span class="zd-item-qty">· {md_escape(e.item.quantity)}</span>' if e.item.quantity else ""
                        alerta_txt = f" · {md_escape(e.item.alerta)}" if e.item.alerta else ""
                        st.markdown(
                            f'<div class="zd-item-name">{md_escape(e.item.name)}{qty_txt}</div>'
                            f'<div class="zd-item-meta">{status_badge(e.status, when)}{alerta_txt}</div>',
                            unsafe_allow_html=True,
                        )
                        idx = pantry.items.index(e.item)
                        btn_a, btn_b = st.columns(2, gap="small")
                        if btn_a.button("Usei", key=f"used_{i}", use_container_width=True):
                            pantry.items.pop(idx)
                            pantry.used += 1
                            save()
                            st.rerun()
                        if btn_b.button("Descartei", key=f"disc_{i}", use_container_width=True):
                            pantry.items.pop(idx)
                            pantry.discarded += 1
                            save()
                            st.rerun()

        expired = [e for e in entries if e.status == ExpiryStatus.EXPIRED]
        if expired:
            st.warning(
                "Vencidos (ficam fora das sugestões): "
                + ", ".join(md_escape(e.item.name) for e in expired)
            )

    with right:
        st.subheader("O que fazer com isso?")
        pref = st.text_input(
            "Vontade ou ocasião (opcional)",
            placeholder="ex.: sobremesa, jantar rápido, algo leve",
        )
        c1, c2 = st.columns([3, 2])
        chosen = c1.multiselect("Restrições alimentares", RESTRICTION_OPTIONS, placeholder="Selecione se tiver")
        extra = c2.text_input("Outras restrições", placeholder="separe por vírgula")
        restrictions = chosen + [r.strip() for r in extra.split(",") if r.strip()]

        if st.button("Sugerir receitas", key="suggest", type="primary", use_container_width=True):
            with st.spinner("Buscando as melhores receitas para sua despensa…"):
                st.session_state.result = orch.handle(
                    Request(
                        items=list(pantry.items),
                        today=today,
                        restrictions=restrictions,
                        preference=pref,
                        assume_staples=assume_staples,
                        top_n=top_n,
                    )
                )

        res = st.session_state.get("result")
        if res is not None:
            if res.unknown:
                st.info("Sem receitas na base para: " + ", ".join(md_escape(u) for u in res.unknown))
            if res.message and not res.suggestions:
                st.warning(res.message)
            else:
                with st.container(border=True):
                    if advanced_mode:
                        st.caption("Redigida pelo LLM" if res.explanation.source == "llm" else "Explicação por regras")
                    st.markdown(res.explanation.text)
                    if advanced_mode and res.explanation.error:
                        st.caption(res.explanation.error)
                if advanced_mode and res.removed_by_restrictions:
                    st.caption(f"{res.removed_by_restrictions} receita(s) candidatas removidas pelas restrições.")
                for n, s in enumerate(res.suggestions, start=1):
                    r = s.recipe
                    with st.container(border=True):
                        head_l, head_r = st.columns([7, 3])
                        title_prefix = f"[R{n}] " if advanced_mode else ""
                        head_l.markdown(
                            f'<p class="zd-recipe-title">{title_prefix}{md_escape(r.title)}</p>',
                            unsafe_allow_html=True,
                        )
                        head_r.markdown(
                            f'<div class="zd-match-wrap"><span class="zd-match-pill">'
                            f'{s.coverage:.0%} em casa</span></div>',
                            unsafe_allow_html=True,
                        )
                        st.progress(min(max(float(s.coverage), 0.0), 1.0))

                        if advanced_mode:
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Você já tem", f"{s.coverage:.0%}")
                            m2.metric("Urgência aproveitada", f"{s.urgency_share:.0%}")
                            m3.metric("Similaridade", f"{s.semantic:.2f}")

                        used_names = ", ".join(md_escape(e.item.name) for e in s.used)
                        st.markdown(f"**Da sua despensa:** {used_names}")
                        if s.staples:
                            st.markdown("**Itens básicos:** " + ", ".join(md_escape(x) for x in s.staples))
                        falta_txt = ", ".join(md_escape(x) for x in s.missing) if s.missing else "Você já tem tudo!"
                        st.markdown(f"**Falta:** {falta_txt}")

                        with st.expander("Ingredientes e modo de preparo"):
                            st.markdown("\n".join(f"- {md_escape(x)}" for x in r.ingredients))
                            st.markdown("\n".join(f"{i}. {md_escape(x)}" for i, x in enumerate(r.steps, 1)))
                        if advanced_mode:
                            st.markdown(
                                f"<small>Fonte: [{md_escape(r.source)}]({r.url}) · revisão de "
                                f"{r.revision_date} · {r.license}</small>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<small><a href="{r.url}" target="_blank">Abrir receita completa no '
                                f'{md_escape(r.source)}</a></small>',
                                unsafe_allow_html=True,
                            )
                if advanced_mode:
                    with st.expander("Como os agentes chegaram aqui (rastro)"):
                        st.dataframe(
                            pd.DataFrame(
                                [{"agente": t.agent, "ação": t.action, "detalhe": t.detail, "ms": round(t.ms, 1)}
                                 for t in res.trace]
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )


def render_ask_section() -> None:
    st.subheader("Pergunte sobre conservação e aproveitamento")
    st.markdown(
        "Tire dúvidas sobre como guardar melhor seus alimentos ou como aproveitar o que está quase vencendo. "
        "Ex.: *o tomate está ficando mole, o que eu faço?*"
    )
    risky = at_risk_items(assess(pantry.items, date.today()))
    if risky:
        c1, c2 = st.columns([3, 2])
        pick = c1.selectbox("Itens que pedem atenção na despensa", risky)
        if c2.button("O que faço com ele?", key="alert_ask", use_container_width=True):
            with st.spinner("Buscando nas cartilhas e nas receitas…"):
                st.session_state.ask = orch.ask(
                    alert_question(pick),
                    list(pantry.items),
                    date.today(),
                    alert=True,
                    assume_staples=assume_staples,
                )
    with st.form("ask_form"):
        question = st.text_input("Sua pergunta", placeholder="ex.: como guardar alface para não murchar?")
        if st.form_submit_button("Perguntar", type="primary", use_container_width=True) and question.strip():
            with st.spinner("Buscando resposta…"):
                st.session_state.ask = orch.ask(
                    question.strip(),
                    list(pantry.items),
                    date.today(),
                    assume_staples=assume_staples,
                )
    if st.session_state.get("ask") is not None:
        show_ask(st.session_state.ask)
    st.caption("O app não diz se um alimento está próprio para consumo: na dúvida, descarte.")


def render_cmp_section() -> None:
    st.subheader("LLM sozinho × recuperação (RAG)")
    st.markdown(
        "Mesma despensa, duas abordagens. Medimos **quanto de cada receita a pessoa não tem** "
        "(fora da despensa e dos itens básicos) e se a receita tem **fonte verificável**."
    )
    if orch.llm is None:
        st.info("A comparação precisa do LLM ligado (veja a barra lateral). As sugestões do RAG continuam funcionando sem ele.")
    elif not pantry.items:
        st.info("Cadastre itens na despensa primeiro.")
    elif st.button("Comparar agora", key="compare", type="primary"):
        from zerodesperdicio.evaluation import llm_only_recipes, outside_pantry_rate
        from zerodesperdicio.llm import LLMError

        entries = [e for e in assess(pantry.items, date.today()) if e.status != ExpiryStatus.EXPIRED]
        keys = {e.key for e in entries}
        staples = STAPLES if assume_staples else frozenset()
        rows = []
        try:
            for rec in llm_only_recipes(orch.llm, [e.item.name for e in entries]):
                rows.append({
                    "abordagem": "LLM sozinho",
                    "receita": rec["titulo"],
                    "fora da despensa": outside_pantry_rate(rec["ingredientes"], keys, staples),
                    "fonte": "—",
                })
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Falha inesperada do LLM: {exc.__class__.__name__}")
        res = orch.handle(Request(items=list(pantry.items), today=date.today(), top_n=3, assume_staples=assume_staples))
        for s in res.suggestions:
            rows.append({
                "abordagem": "RAG",
                "receita": s.recipe.title,
                "fora da despensa": outside_pantry_rate(s.recipe.ingredient_names, keys, staples),
                "fonte": s.recipe.url,
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "fora da despensa": st.column_config.NumberColumn(format="percent"),
                    "fonte": st.column_config.LinkColumn(),
                },
            )
            summary = df.groupby("abordagem")["fora da despensa"].mean().reset_index()
            st.dataframe(
                summary,
                hide_index=True,
                column_config={"fora da despensa": st.column_config.NumberColumn("média fora da despensa", format="percent")},
            )


def render_data_section() -> None:
    s = data_manifest["stats"]
    st.subheader("Pipeline de dados")
    c = st.columns(4)
    c[0].metric("Páginas lidas", f"{s['pages']:,}".replace(",", "."))
    c[1].metric("Receitas na base", f"{s['recipes']:,}".replace(",", "."))
    c[2].metric("Ingredientes distintos", f"{s['unique_keys']:,}".replace(",", "."))
    c[3].metric("Linhas sem ingrediente reconhecido", f"{s['lines_without_key'] / max(s['ingredient_lines'], 1):.1%}")
    funnel = pd.DataFrame([
        {"etapa": "1. variações de receita extraídas", "receitas": s["parsed"]},
        {"etapa": "2. sem bebidas alcoólicas", "receitas": s["parsed"] - s["dropped_alcohol"]},
        {"etapa": "3. com ≥ 2 ingredientes e preparo",
         "receitas": s["parsed"] - s["dropped_alcohol"] - s["dropped_few_ingredients"] - s["dropped_no_steps"]},
        {"etapa": "4. sem duplicatas (base final)", "receitas": s["recipes"]},
    ])
    base = alt.Chart(funnel).encode(
        y=alt.Y("etapa:N", sort=None, title=None),
        x=alt.X("receitas:Q", title="receitas"),
        tooltip=["etapa", "receitas"],
    )
    st.altair_chart(
        base.mark_bar(color=CHART_COLOR, cornerRadiusEnd=4, height=22)
        + base.mark_text(align="left", dx=4).encode(text="receitas:Q"),
        use_container_width=True,
    )
    st.caption(
        f"Fonte: {data_manifest['source']} ({data_manifest['license']}). "
        f"{data_manifest['policy'].capitalize()}. Gerado em {data_manifest['built_at']}."
    )
    if "manual_sample_accuracy" in data_manifest:
        m = data_manifest["manual_sample_accuracy"]
        st.caption(
            f"Conferência manual da normalização: {m['correct']}/{m['n']} linhas corretas "
            f"(amostra aleatória, semente {m['seed']})."
        )

    st.subheader("Ingredientes mais frequentes")
    top = pd.DataFrame(s["top_keys"][:20], columns=["ingrediente", "receitas"])
    chart = alt.Chart(top).encode(
        y=alt.Y("ingrediente:N", sort="-x", title=None),
        x=alt.X("receitas:Q", title="receitas que usam"),
        tooltip=["ingrediente", "receitas"],
    )
    st.altair_chart(chart.mark_bar(color=CHART_COLOR, cornerRadiusEnd=4, height=14), use_container_width=True)

    st.subheader("Versão em produção")
    kind, text = production_message(prod_info)
    getattr(st, kind)(text)
    st.caption(RESTART_NOTE)

    st.subheader("Qualidade da recuperação")
    ev, origem = panel_eval(prod_info)
    if ev is not None:
        names = {
            "semantic": "só semântica (embeddings)",
            "lexical": "só ingredientes (índice invertido)",
            "hybrid": "híbrida + ranking (usada no app)",
        }
        st.dataframe(
            pd.DataFrame([{"modo": names[k], **ev[k]} for k in ("semantic", "lexical", "hybrid")]),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"{origem} Teste 'known item': {ev['n']} receitas sorteadas (semente {ev['seed']}); a despensa "
            f"recebe {ev['keep']:.0%} dos ingredientes de cada uma e medimos se a própria receita volta "
            "entre as k primeiras. MRR = média de 1/posição."
        )
    else:
        st.info(f"{origem} Rode `make eval` para medir a recuperação.")


def render_monitoring_section() -> None:
    st.subheader("Modelos em produção")
    st.dataframe(
        pd.DataFrame(
            registry_overview({
                "zd-rag-receitas": ["hybrid_recall_at_10", "hybrid_mrr"],
                "zd-frescor": ["f1_macro", "recall_estragado"],
                "zd-explicacao": ["citacoes_validas", "afirmacoes_seguro"],
                "zd-rag-documentos": ["hybrid_page_recall_at_5", "roteador_acuracia", "pagina_citada_correta"],
            })
        ),
        hide_index=True,
        use_container_width=True,
        column_config={
            "modelo": "Modelo",
            "producao": "Produção",
            "metricas": "Métricas do portão",
            "desde": "Desde (UTC)",
        },
    )
    st.caption("Versões e métricas do registro do MLflow (make status). Mudanças valem após reiniciar o app.")

    st.subheader("Frescor por foto: correções e retreino")
    situacao = feedback.situacao(vision_model.treinado_em)
    c = st.columns(4)
    c[0].metric("Análises", situacao["analises"])
    c[1].metric("Respostas das pessoas", situacao["correcoes"])
    c[2].metric("O app errou", situacao["erradas"])
    c[3].metric(
        "Erros nas últimas 30",
        "—" if situacao["taxa_correcao_30"] is None else f"{situacao['taxa_correcao_30']:.0%}",
    )
    if situacao["retreinar"]:
        st.warning(f"**Hora de retreinar:** {situacao['motivo']}. Rode `make retrain`.")
    st.caption(
        f"O aviso de retreino aparece com {feedback.CORRECOES_PARA_RETREINAR} erros novos ou mais de "
        f"{feedback.TAXA_PARA_RETREINAR:.0%} de erro nas últimas {feedback.JANELA} análises."
    )

    st.subheader("Explicações com LLM (LLMOps)")
    all_events = telemetry.read_events()
    events = [e for e in all_events if e.get("tipo", "explicacao") == "explicacao"]
    questions = [e for e in all_events if e.get("tipo") == "pergunta"]
    if not events:
        st.info("Nenhuma explicação registrada ainda. Use **Sugerir receitas** na aba principal.")
    else:
        s = telemetry.summarize(events)
        c = st.columns(4)
        c[0].metric("Explicações", s["explicacoes"])
        c[1].metric("Chamadas ao LLM", s["chamadas_llm"])
        c[2].metric("Barradas por citação", f"{s['barradas_por_citacao']} ({pct(s['taxa_barradas'])})")
        c[3].metric("Tempo p95 do LLM", "—" if s["p95_ms_llm"] is None else f"{s['p95_ms_llm'] / 1000:.1f} s")
        st.caption(
            f"Respostas do LLM aceitas: {s['respostas_aceitas']} · recusas: {s['recusas']} · "
            f"erros: {s['erros']} · caíram para regras: {pct(s['taxa_fallback'])} das chamadas."
        )
        st.caption(f"Tokens enviados ao LLM: {s['tokens_entrada']} · recebidos: {s['tokens_saida']}.")
        st.markdown("**Por versão do prompt**")
        st.dataframe(
            pd.DataFrame(telemetry.by_prompt_version(events)),
            hide_index=True,
            use_container_width=True,
            column_config={
                "taxa_barradas": st.column_config.NumberColumn(format="percent"),
                "taxa_fallback": st.column_config.NumberColumn(format="percent"),
            },
        )
        st.markdown("**Últimas explicações**")
        cols = ["quando", "origem", "modelo", "prompt_versao", "motivo", "ms", "n_sugestoes"]
        st.dataframe(pd.DataFrame(list(reversed(events[-20:])), columns=cols), hide_index=True, use_container_width=True)

    custo = telemetry.custo_estimado(all_events)
    if custo["usd"] is not None:
        st.caption(
            f"Custo estimado do LLM (explicações e perguntas): US$ {custo['usd']:.4f} em "
            f"{custo['chamadas']} chamadas, pelo preço de tabela."
        )

    st.subheader("Respostas às perguntas (documentos)")
    if not questions:
        st.info("Nenhuma pergunta registrada ainda. Use a aba **Perguntas**.")
    else:
        q = telemetry.summarize(questions)
        c = st.columns(4)
        c[0].metric("Perguntas", q["explicacoes"])
        c[1].metric("Chamadas ao LLM", q["chamadas_llm"])
        c[2].metric("Barradas", f"{q['barradas_por_citacao']} ({pct(q['taxa_barradas'])})")
        c[3].metric("Tempo p95 do LLM", "—" if q["p95_ms_llm"] is None else f"{q['p95_ms_llm'] / 1000:.1f} s")
        st.dataframe(
            pd.DataFrame(telemetry.by_prompt_version(questions)),
            hide_index=True,
            use_container_width=True,
            column_config={
                "taxa_barradas": st.column_config.NumberColumn(format="percent"),
                "taxa_fallback": st.column_config.NumberColumn(format="percent"),
            },
        )


# ------------------------------------------------------------------ conteúdo ativo
active = st.session_state.active_nav
if active == "Câmera":
    render_camera_tab(orch, pantry, save)
elif active == "Despensa e sugestões":
    render_pantry_section()
elif active == "Perguntas":
    render_ask_section()
elif active == "LLM × RAG":
    render_cmp_section()
elif active == "Dados e métricas":
    render_data_section()
elif active == "Monitoramento":
    render_monitoring_section()

# ------------------------------------------------------------------ barra home inferior
with st.container():
    st.markdown('<div class="zd-bottom-nav-marker"></div>', unsafe_allow_html=True)
    nav_cols = st.columns(len(nav_items), gap="small")
    for idx, (nav_key, nav_label) in enumerate(nav_items):
        is_active = st.session_state.active_nav == nav_key
        if nav_cols[idx].button(
            nav_label,
            key=f"nav_{nav_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_nav = nav_key
            st.rerun()
