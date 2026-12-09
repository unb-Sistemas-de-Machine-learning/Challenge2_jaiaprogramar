"""ZeroDesperdício — interface Streamlit.

Rodar:  make app   (ou  .venv/bin/streamlit run app/streamlit_app.py)

Quem usa o app vê Despensa, Receitas, Câmera e Dúvidas. Acrescente `?tecnico=1` ao endereço para
ver também o estado do sistema, as comparações, as métricas, o monitoramento e o rastro dos agentes.
Isso só organiza a tela; não é controle de acesso.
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
from zerodesperdicio.mlops import documentos, frescor
from zerodesperdicio.app_support import (RESTART_NOTE, build_orchestrator, panel_eval, production_message,
                                         registry_overview, sem_marcadores)
from zerodesperdicio.camera_ui import render_camera_tab
from zerodesperdicio.index import read_manifest
from zerodesperdicio.ingredient_rules import STAPLES
from zerodesperdicio.pantry import ExpiryStatus, PantryItem, PantryState, PantryStore, assess
from zerodesperdicio.textutil import md_escape

CHART_COLOR = "#3D8B5E"  # validado (dataviz) contra superfície clara e escura
RESTRICTION_OPTIONS = ["lactose", "glúten", "frutos do mar", "carne", "amendoim", "ovo"]

tecnico = st.query_params.get("tecnico") == "1"
st.set_page_config(page_title="ZeroDesperdício", page_icon="🥕", layout="wide" if tecnico else "centered",
                   initial_sidebar_state="expanded" if tecnico else "collapsed")


@st.cache_resource(show_spinner="Preparando as receitas…")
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


def save():
    store.save(st.session_state.pantry)


st.header(":green[:material/eco:] ZeroDesperdício")
st.caption("Use o que você já tem em casa antes que estrague.")

try:
    orch, prod_info = get_orchestrator(str(config.root()))
except DataNotReady as exc:
    st.error(f"**Dados ainda não preparados.** {exc}")
    st.markdown("Rode estes comandos na pasta do projeto e recarregue a página:")
    st.code("make setup   # instala as dependências (uv)\n"
            ".venv/bin/python -I -m zerodesperdicio.pipeline fetch   # baixa o Wikilivros (~5 min)\n"
            ".venv/bin/python -I -m zerodesperdicio.pipeline build   # gera a base de receitas\n"
            ".venv/bin/python -I -m zerodesperdicio.index build      # gera o índice vetorial",
            language="bash")
    st.stop()



@st.cache_resource(show_spinner=False)
def get_vision_model(root: str):
    return frescor.modelo_de_producao()


# o classificador de frescor também vem do registro (marca `producao`); mudanças valem ao reiniciar
vision_model = get_vision_model(str(config.root()))
orch.vision_model_path, orch.vision_version = vision_model.caminho, vision_model.versao
orch.vision_notice = vision_model.aviso


@st.cache_resource(show_spinner=False)
def get_docs_config(root: str):
    return documentos.config_de_producao()


# idem para a busca nos documentos (pesos e número de trechos)
docs_config = get_docs_config(str(config.root()))
orch.docs_weights, orch.docs_k = docs_config.pesos, docs_config.k

data_manifest = json.loads(config.manifest_path().read_text(encoding="utf-8"))
index_manifest = read_manifest(config.index_dir()) or {}

# ------------------------------------------------------------------ barra lateral (só no modo técnico)
if tecnico:
    with st.sidebar:
        st.subheader("Estado do sistema")
        st.markdown(f"📚 **Base:** {len(orch.recipes):,} receitas".replace(",", "."))
        st.caption(f"{data_manifest['source']} · {data_manifest['license']}")
        st.markdown(f"🧭 **Índice:** {index_manifest.get('count', 0):,} vetores".replace(",", "."))
        st.caption(index_manifest.get("model", ""))
        if orch.llm is not None:
            st.markdown(f"🤖 **LLM:** ligado ({orch.llm.name})")
        else:
            st.markdown("🤖 **LLM:** desligado — explicação por regras")
            st.caption("Para ligar: copie `.env.example` para `.env` e preencha `ANTHROPIC_API_KEY`.")

nomes = [":material/kitchen: Despensa", ":material/restaurant: Receitas", ":material/photo_camera: Câmera",
         ":material/help: Dúvidas"]
if tecnico:
    nomes += ["LLM × RAG", "Dados e métricas", "Monitoramento"]
abas = st.tabs(nomes)
tab_main, tab_rec, tab_cam, tab_ask = abas[:4]


def pct(v):
    return "—" if v is None else f"{v:.0%}"


def at_risk_items(entries) -> list[str]:
    """Itens com alerta de frescor (câmera) ou que vencem hoje/em breve: pedem orientação já."""
    out = []
    for e in entries:
        if getattr(e.item, "alerta", "") or e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON):
            if e.item.name not in out:
                out.append(e.item.name)
    return out


def situacao_do_item(e) -> tuple[str, str]:
    """Texto e cor do selo de validade."""
    if e.status == ExpiryStatus.EXPIRED:
        return "Vencido", "red"
    if e.status == ExpiryStatus.UNKNOWN or e.days_left is None:
        return "Sem data", "gray"
    if e.days_left == 0:
        return "Vence hoje", "red"
    plural = "" if e.days_left == 1 else "s"
    return f"Vence em {e.days_left} dia{plural}", "orange" if e.status == ExpiryStatus.SOON else "green"


def show_trace(trace) -> None:
    with st.expander("Como os agentes chegaram aqui (rastro)"):
        st.dataframe(pd.DataFrame([{"agente": t.agent, "ação": t.action, "detalhe": t.detail,
                                    "ms": round(t.ms, 1)} for t in trace]),
                     hide_index=True, use_container_width=True)


def show_ask(ans_res) -> None:
    r = ans_res.route
    if tecnico:
        st.caption(f"🧭 Roteador: **{' + '.join(r.bases)}** — {r.reason}"
                   + (f" · alimentos: {', '.join(r.foods)}" if r.foods else ""))
    if ans_res.docs_warning:
        st.warning(ans_res.docs_warning + " Rode `make docs` para gerar a base de documentos." if tecnico
                   else "As cartilhas não estão disponíveis agora.")
    a = ans_res.answer
    with st.container(border=True):
        if tecnico:
            st.caption("🤖 redigida pelo LLM" if a.source == "llm" else "📏 resposta por regras")
            st.markdown(a.text)
            if a.error:
                st.caption(f"⚠️ {a.error}")
        else:
            st.markdown(sem_marcadores(a.text, ans_res.hits))
            if a.source == "llm":
                st.caption("Texto escrito por inteligência artificial: confira nas fontes abaixo.")
    if ans_res.suggestions:
        st.markdown("**Receitas para usar logo**")
        for i, s_ in enumerate(ans_res.suggestions, start=1):
            falta = ", ".join(md_escape(x) for x in s_.missing) or "nada 🎉"
            marca = f"[R{i}] " if tecnico else "- "
            st.markdown(f"{marca}[{md_escape(s_.recipe.title)}]({s_.recipe.url}) — falta: {falta}")
    if ans_res.hits:
        st.markdown("**Trechos consultados**" if tecnico else "**De onde veio a resposta**")
        trechos = ans_res.hits if tecnico else ([h for h in ans_res.hits if h in a.cited] or ans_res.hits)
        for i, h in enumerate(trechos, start=1):
            marca = f"[D{i}] " if tecnico else ""
            citado = " · citado" if tecnico and h in a.cited else ""
            with st.expander(f"{marca}{h.citation} — {h.chunk.heading or 'trecho'}{citado}"):
                st.markdown(md_escape(h.chunk.text))
    if tecnico:
        show_trace(ans_res.trace)

# ------------------------------------------------------------------ câmera
# Desenhada antes da aba 1: o que a foto salvar já aparece na lista da despensa nesta execução.
with tab_cam:
    render_camera_tab(orch, pantry, save, tecnico)

# ------------------------------------------------------------------ aba Despensa
with tab_main:
    if st.session_state.get("pantry_warning"):
        st.warning(st.session_state.pantry_warning)
    today = date.today()

    with st.form("add_item", clear_on_submit=True):
        st.markdown("**Adicionar alimento**")
        c1, c2, c3 = st.columns([4, 3, 3])
        name = c1.text_input("Alimento", placeholder="ex.: tomate")
        qty = c2.text_input("Quantidade", placeholder="ex.: 3 unidades")
        exp = c3.date_input("Validade", value=None, format="DD/MM/YYYY", help="Deixe vazio se não souber.")
        if st.form_submit_button("Adicionar", type="primary", use_container_width=True):
            if name.strip():
                pantry.items.append(PantryItem(name.strip(), qty.strip(), exp))
                save()
            else:
                st.warning("Escreva o nome do alimento.")

    if not pantry.items:
        st.info("Sua despensa está vazia. Adicione o que você tem em casa ou veja um exemplo.")
        if st.button("Carregar exemplo", key="load_example", use_container_width=True):
            pantry.items = example_items(today)
            save()
            st.rerun()

    entries = assess(pantry.items, today)
    if entries:
        urgentes = sum(e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON) for e in entries)
        vencidos = sum(e.status == ExpiryStatus.EXPIRED for e in entries)
        with st.container(horizontal=True):
            st.badge(f"{len(entries)} na despensa", color="green")
            if urgentes:
                st.badge(f"{urgentes} para usar logo", color="orange")
            if vencidos:
                st.badge(f"{vencidos} vencido{'s' if vencidos > 1 else ''}", color="red")
    for i, e in enumerate(entries):
        with st.container(border=True):
            info, botoes = st.columns([3, 2], vertical_alignment="center")
            with info:
                qty_txt = f" · {md_escape(e.item.quantity)}" if e.item.quantity else ""
                st.markdown(f"**{md_escape(e.item.name)}**{qty_txt}")
                texto, cor = situacao_do_item(e)
                st.badge(texto, color=cor)
                if e.item.alerta:
                    st.caption(f"📷 {md_escape(e.item.alerta)}")
            idx = pantry.items.index(e.item)
            with botoes.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Usei", key=f"used_{i}"):
                    pantry.items.pop(idx)
                    pantry.used += 1
                    save()
                    st.rerun()
                if st.button("Descartei", key=f"disc_{i}"):
                    pantry.items.pop(idx)
                    pantry.discarded += 1
                    save()
                    st.rerun()
    if any(e.status == ExpiryStatus.EXPIRED for e in entries):
        st.caption("Itens vencidos não entram nas sugestões de receita.")
    if pantry.used or pantry.discarded:
        st.caption(f"Até agora: {pantry.used} aproveitados · {pantry.discarded} descartados")
    if entries:
        with st.expander("Mais opções"):
            with st.container(horizontal=True):
                if st.button("Carregar exemplo", key="load_example"):
                    pantry.items = example_items(today)
                    save()
                    st.rerun()
                if st.button("Limpar despensa", key="clear"):
                    pantry.items = []
                    save()
                    st.rerun()

# ------------------------------------------------------------------ aba Receitas
with tab_rec:
    st.subheader("O que cozinhar hoje?")
    st.caption("As sugestões começam pelo que vence primeiro na sua despensa.")
    pref = st.text_input("Está com vontade de quê? (opcional)", placeholder="ex.: sobremesa, jantar rápido")
    with st.expander("Preferências e restrições"):
        chosen = st.multiselect("Não posso comer", RESTRICTION_OPTIONS, placeholder="Escolha")
        extra = st.text_input("Outra coisa que não posso comer", placeholder="separe por vírgula")
        top_n = st.slider("Quantas sugestões", 3, 10, 5)
        assume_staples = st.checkbox("Tenho o básico: água, sal, açúcar, óleo e pimenta", value=True)
    restrictions = chosen + [r.strip() for r in extra.split(",") if r.strip()]
    if st.button("Sugerir receitas", key="suggest", type="primary", use_container_width=True):
        if not pantry.items:
            st.session_state.pop("result", None)
            st.info("Adicione alimentos na aba **Despensa** para receber sugestões.")
        else:
            with st.spinner("Procurando receitas…"):
                st.session_state.result = orch.handle(Request(
                    items=list(pantry.items), today=date.today(), restrictions=restrictions,
                    preference=pref, assume_staples=assume_staples, top_n=top_n))

    res = st.session_state.get("result")
    if res is not None:
        if res.unknown:
            st.info("Não achei receitas com: " + ", ".join(md_escape(u) for u in res.unknown))
        if res.message and not res.suggestions:
            st.warning(res.message)
        else:
            if tecnico:
                badge = "🤖 redigida pelo LLM" if res.explanation.source == "llm" else "📏 explicação por regras"
                with st.container(border=True):
                    st.caption(badge)
                    st.markdown(res.explanation.text)
                    if res.explanation.error:
                        st.caption(f"⚠️ {res.explanation.error}")
            elif res.explanation.source == "llm":
                with st.container(border=True):
                    st.markdown(sem_marcadores(res.explanation.text))
                    st.caption("Texto escrito por inteligência artificial: confira a receita.")
            if any(e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON) for s in res.suggestions for e in s.used):
                st.caption("Antes de usar o que está vencendo, confira cheiro, aspecto e como foi guardado.")
            if res.removed_by_restrictions:
                st.caption(f"{res.removed_by_restrictions} receita(s) ficaram de fora por causa das restrições.")
            for n, s in enumerate(res.suggestions, start=1):
                r = s.recipe
                with st.container(border=True):
                    titulo = f"[R{n}] {md_escape(r.title)}" if tecnico else md_escape(r.title)
                    st.markdown(f"#### {titulo}")
                    with st.container(horizontal=True):
                        if not s.missing:
                            st.badge("Você tem tudo", color="green")
                        if any(e.status in (ExpiryStatus.TODAY, ExpiryStatus.SOON) for e in s.used):
                            st.badge("Usa o que vence logo", color="orange")
                    st.markdown("**Da sua despensa:** " + ", ".join(md_escape(e.item.name) for e in s.used))
                    if s.missing:
                        st.markdown("**Falta:** " + ", ".join(md_escape(x) for x in s.missing))
                    if tecnico:
                        st.caption(f"pontuação {s.score:.2f} · já tem {s.coverage:.0%} · urgência aproveitada "
                                   f"{s.urgency_share:.0%} · similaridade {s.semantic:.2f}"
                                   + (f" · básicos: {', '.join(s.staples)}" if s.staples else ""))
                    with st.expander("Ver receita"):
                        st.markdown("**Ingredientes**")
                        st.markdown("\n".join(f"- {md_escape(x)}" for x in r.ingredients))
                        st.markdown("**Modo de preparo**")
                        st.markdown("\n".join(f"{i}. {md_escape(x)}" for i, x in enumerate(r.steps, 1)))
                    st.markdown(f"<small>Fonte: [{md_escape(r.source)}]({r.url}) · revisão de "
                                f"{r.revision_date} · {r.license}</small>", unsafe_allow_html=True)
            if tecnico:
                show_trace(res.trace)

# ------------------------------------------------------------------ aba Dúvidas
with tab_ask:
    st.subheader("Como guardar e aproveitar melhor?")
    st.caption("As respostas vêm do Guia Alimentar e de cartilhas, com a página indicada, e das receitas.")
    risky = at_risk_items(assess(pantry.items, date.today()))
    if risky:
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        pick = c1.selectbox("Precisa usar logo", risky)
        if c2.button("O que faço com ele?", key="alert_ask", use_container_width=True):
            with st.spinner("Procurando a resposta…"):
                st.session_state.ask = orch.ask(alert_question(pick), list(pantry.items), date.today(),
                                                alert=True, assume_staples=assume_staples)
    with st.form("ask_form"):
        question = st.text_input("Sua pergunta", placeholder="ex.: como guardar alface para não murchar?")
        if st.form_submit_button("Perguntar", type="primary", use_container_width=True) and question.strip():
            with st.spinner("Procurando a resposta…"):
                st.session_state.ask = orch.ask(question.strip(), list(pantry.items), date.today(),
                                                assume_staples=assume_staples)
    if st.session_state.get("ask") is not None:
        show_ask(st.session_state.ask)

st.divider()
st.caption("O app não garante que um alimento esteja próprio para consumo: na dúvida, descarte. Não substitui "
           "orientação de nutricionista. Receitas do Wikilivros (CC BY-SA 4.0), que podem ter erros.")

if not tecnico:
    st.stop()
tab_cmp, tab_data, tab_mon = abas[4:]

# ------------------------------------------------------------------ aba 2
with tab_cmp:
    st.subheader("LLM sozinho × recuperação (RAG)")
    st.markdown("Mesma despensa, duas abordagens. Medimos **quanto de cada receita a pessoa não tem** "
                "(fora da despensa e dos itens básicos) e se a receita tem **fonte verificável**.")
    if orch.llm is None:
        st.info("A comparação precisa do LLM ligado (veja a barra lateral). As sugestões do RAG continuam "
                "funcionando sem ele.")
    elif not pantry.items:
        st.info("Cadastre itens na despensa primeiro.")
    elif st.button("Comparar agora", key="compare"):
        from zerodesperdicio.evaluation import llm_only_recipes, outside_pantry_rate
        from zerodesperdicio.llm import LLMError

        entries = [e for e in assess(pantry.items, date.today()) if e.status != ExpiryStatus.EXPIRED]
        keys = {e.key for e in entries}
        staples = STAPLES if assume_staples else frozenset()
        rows = []
        try:
            for rec in llm_only_recipes(orch.llm, [e.item.name for e in entries]):
                rows.append({"abordagem": "LLM sozinho", "receita": rec["titulo"],
                             "fora da despensa": outside_pantry_rate(rec["ingredientes"], keys, staples),
                             "fonte": "—"})
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:  # o LLM nunca derruba a tela
            st.error(f"Falha inesperada do LLM: {exc.__class__.__name__}")
        res = orch.handle(Request(items=list(pantry.items), today=date.today(), top_n=3,
                                  assume_staples=assume_staples))
        for s in res.suggestions:
            rows.append({"abordagem": "RAG", "receita": s.recipe.title,
                         "fora da despensa": outside_pantry_rate(s.recipe.ingredient_names, keys, staples),
                         "fonte": s.recipe.url})
        df = pd.DataFrame(rows)
        if not df.empty:
            st.dataframe(df, hide_index=True, use_container_width=True,
                         column_config={"fora da despensa": st.column_config.NumberColumn(format="percent"),
                                        "fonte": st.column_config.LinkColumn()})
            summary = df.groupby("abordagem")["fora da despensa"].mean().reset_index()
            st.dataframe(summary, hide_index=True,
                         column_config={"fora da despensa": st.column_config.NumberColumn(
                             "média fora da despensa", format="percent")})

# ------------------------------------------------------------------ aba 3
with tab_data:
    s = data_manifest["stats"]
    st.subheader("Pipeline de dados")
    c = st.columns(4)
    c[0].metric("Páginas lidas", f"{s['pages']:,}".replace(",", "."))
    c[1].metric("Receitas na base", f"{s['recipes']:,}".replace(",", "."))
    c[2].metric("Ingredientes distintos", f"{s['unique_keys']:,}".replace(",", "."))
    c[3].metric("Linhas sem ingrediente reconhecido",
                f"{s['lines_without_key'] / max(s['ingredient_lines'], 1):.1%}")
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
        tooltip=["etapa", "receitas"])
    st.altair_chart(base.mark_bar(color=CHART_COLOR, cornerRadiusEnd=4, height=22)
                    + base.mark_text(align="left", dx=4).encode(text="receitas:Q"),
                    use_container_width=True)
    st.caption(f"Fonte: {data_manifest['source']} ({data_manifest['license']}). "
               f"{data_manifest['policy'].capitalize()}. Gerado em {data_manifest['built_at']}.")
    if "manual_sample_accuracy" in data_manifest:
        m = data_manifest["manual_sample_accuracy"]
        st.caption(f"Conferência manual da normalização: {m['correct']}/{m['n']} linhas corretas "
                   f"(amostra aleatória, semente {m['seed']}).")

    st.subheader("Ingredientes mais frequentes")
    top = pd.DataFrame(s["top_keys"][:20], columns=["ingrediente", "receitas"])
    chart = alt.Chart(top).encode(
        y=alt.Y("ingrediente:N", sort="-x", title=None),
        x=alt.X("receitas:Q", title="receitas que usam"),
        tooltip=["ingrediente", "receitas"])
    st.altair_chart(chart.mark_bar(color=CHART_COLOR, cornerRadiusEnd=4, height=14), use_container_width=True)

    st.subheader("Versão em produção")
    kind, text = production_message(prod_info)
    getattr(st, kind)(text)
    st.caption(RESTART_NOTE)

    st.subheader("Qualidade da recuperação")
    ev, origem = panel_eval(prod_info)
    if ev is not None:
        names = {"semantic": "só semântica (embeddings)", "lexical": "só ingredientes (índice invertido)",
                 "hybrid": "híbrida + ranking (usada no app)"}
        st.dataframe(pd.DataFrame([{"modo": names[k], **ev[k]} for k in ("semantic", "lexical", "hybrid")]),
                     hide_index=True, use_container_width=True)
        st.caption(f"{origem} Teste 'known item': {ev['n']} receitas sorteadas (semente {ev['seed']}); a despensa "
                   f"recebe {ev['keep']:.0%} dos ingredientes de cada uma e medimos se a própria receita volta "
                   "entre as k primeiras. MRR = média de 1/posição.")
    else:
        st.info(f"{origem} Rode `make eval` para medir a recuperação.")

# ------------------------------------------------------------------ aba 4
with tab_mon:
    st.subheader("Modelos em produção")
    st.dataframe(pd.DataFrame(registry_overview({
        "zd-rag-receitas": ["hybrid_recall_at_10", "hybrid_mrr"],
        "zd-frescor": ["f1_macro", "recall_estragado"],
        "zd-explicacao": ["citacoes_validas", "afirmacoes_seguro"],
        "zd-rag-documentos": ["hybrid_page_recall_at_5", "roteador_acuracia", "pagina_citada_correta"],
    })), hide_index=True, use_container_width=True,
        column_config={"modelo": "Modelo", "producao": "Produção", "metricas": "Métricas do portão",
                       "desde": "Desde (UTC)"})
    st.caption("Versões e métricas do registro do MLflow (make status). Mudanças valem após reiniciar o app.")

    st.subheader("Frescor por foto: correções e retreino")
    situacao = feedback.situacao(vision_model.treinado_em)
    c = st.columns(4)
    c[0].metric("Análises", situacao["analises"])
    c[1].metric("Respostas das pessoas", situacao["correcoes"])
    c[2].metric("O app errou", situacao["erradas"])
    c[3].metric("Erros nas últimas 30", "—" if situacao["taxa_correcao_30"] is None
                else f"{situacao['taxa_correcao_30']:.0%}")
    if situacao["retreinar"]:
        st.warning(f"**Hora de retreinar:** {situacao['motivo']}. Rode `make retrain`.")
    st.caption(f"O aviso de retreino aparece com {feedback.CORRECOES_PARA_RETREINAR} erros novos ou mais de "
               f"{feedback.TAXA_PARA_RETREINAR:.0%} de erro nas últimas {feedback.JANELA} análises.")

    st.subheader("Explicações com LLM (LLMOps)")
    all_events = telemetry.read_events()
    events = [e for e in all_events if e.get("tipo", "explicacao") == "explicacao"]
    questions = [e for e in all_events if e.get("tipo") == "pergunta"]
    if not events:
        st.info("Nenhuma explicação registrada ainda. Use **Sugerir receitas** na aba Receitas.")
    else:
        s = telemetry.summarize(events)

        c = st.columns(4)
        c[0].metric("Explicações", s["explicacoes"])
        c[1].metric("Chamadas ao LLM", s["chamadas_llm"])
        c[2].metric("Barradas por citação", f"{s['barradas_por_citacao']} ({pct(s['taxa_barradas'])})")
        c[3].metric("Tempo p95 do LLM", "—" if s["p95_ms_llm"] is None else f"{s['p95_ms_llm'] / 1000:.1f} s")
        st.caption(f"Respostas do LLM aceitas: {s['respostas_aceitas']} · recusas: {s['recusas']} · "
                   f"erros: {s['erros']} · caíram para regras: {pct(s['taxa_fallback'])} das chamadas. "
                   "Uma resposta é barrada quando não cita as receitas recuperadas ou cita uma que não existe "
                   "(sinal de alucinação); a pessoa vê a explicação por regras.")
        st.caption(f"Tokens enviados ao LLM: {s['tokens_entrada']} · recebidos: {s['tokens_saida']}.")
        st.markdown("**Por versão do prompt**")
        st.dataframe(pd.DataFrame(telemetry.by_prompt_version(events)), hide_index=True, use_container_width=True,
                     column_config={"taxa_barradas": st.column_config.NumberColumn(format="percent"),
                                    "taxa_fallback": st.column_config.NumberColumn(format="percent")})
        st.markdown("**Últimas explicações**")
        cols = ["quando", "origem", "modelo", "prompt_versao", "motivo", "ms", "n_sugestoes"]
        st.dataframe(pd.DataFrame(list(reversed(events[-20:])), columns=cols), hide_index=True,
                     use_container_width=True)
        st.caption("Log local em data/telemetry/llm_calls.jsonl. Não guarda nada da despensa (nomes, "
                   "quantidades ou datas), só origem, modelo, versão do prompt, motivo e tempo.")

    custo = telemetry.custo_estimado(all_events)
    if custo["usd"] is not None:
        st.caption(f"Custo estimado do LLM (explicações e perguntas): US$ {custo['usd']:.4f} em "
                   f"{custo['chamadas']} chamadas, pelo preço de tabela.")

    st.subheader("Respostas às perguntas (documentos)")
    if not questions:
        st.info("Nenhuma pergunta registrada ainda. Use a aba **Dúvidas**.")
    else:
        q = telemetry.summarize(questions)
        c = st.columns(4)
        c[0].metric("Perguntas", q["explicacoes"])
        c[1].metric("Chamadas ao LLM", q["chamadas_llm"])
        c[2].metric("Barradas", f"{q['barradas_por_citacao']} ({pct(q['taxa_barradas'])})")
        c[3].metric("Tempo p95 do LLM", "—" if q["p95_ms_llm"] is None else f"{q['p95_ms_llm'] / 1000:.1f} s")
        st.caption("Barrada = não citou os trechos, citou um trecho que não existe ou afirmou que um alimento "
                   "está seguro. O log não guarda o texto da pergunta.")
        st.dataframe(pd.DataFrame(telemetry.by_prompt_version(questions)), hide_index=True,
                     use_container_width=True,
                     column_config={"taxa_barradas": st.column_config.NumberColumn(format="percent"),
                                    "taxa_fallback": st.column_config.NumberColumn(format="percent")})
