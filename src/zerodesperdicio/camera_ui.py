"""Aba "Analisar alimento" do app: dois modos, foto única, nada é salvo sem a pessoa confirmar.

- Fruta ou hortaliça: avalia a aparência e o alerta sobe a prioridade na despensa.
- Produto industrializado: leitura da embalagem sugere a validade; a pessoa confere antes de salvar.
"""
from __future__ import annotations

import hashlib
import io
from datetime import date

import pandas as pd
import streamlit as st
from PIL import Image

from . import feedback
from .camera_support import (AVISO_SEGURANCA, MODO_HORTIFRUTI, MODO_INDUSTRIALIZADO,
                             aplicar_foto_na_despensa, ocr_texto)
from .ingredients import ingredient_key
from .pantry import PantryItem
from .textutil import md_escape
from .validade import escolher_validade

_TIPOS = {"validade": "Validade", "fabricacao": "Fabricação", "lote": "Lote", "indefinida": "Sem rótulo"}
_CONFIANCA = {"alta": "Alta", "media": "Média", "baixa": "Baixa", "nenhuma": "Nenhuma"}

_ARQUIVO, _CAMERA = "Enviar arquivo", "Tirar foto"


def _foto() -> bytes | None:
    # Um widget por vez: `st.camera_input` liga a webcam assim que é desenhado, mesmo numa aba escondida.
    origem = st.radio("Como deseja enviar a foto?", [_ARQUIVO, _CAMERA], horizontal=True, key="cam_origem")
    if origem == _CAMERA:
        escolhida = st.camera_input("Aponte para o alimento ou para a data na embalagem", key="cam_photo")
    else:
        escolhida = st.file_uploader("Escolha uma foto do alimento ou da embalagem",
                                     type=["jpg", "jpeg", "png", "webp"], key="cam_upload")
    return escolhida.getvalue() if escolhida is not None else None


def _imagem_valida(foto: bytes) -> bool:
    try:
        Image.open(io.BytesIO(foto)).load()
    except Exception:  # arquivo corrompido levanta OSError, SyntaxError, ValueError...
        return False
    return True


def _hortifruti(orch, pantry, save, foto: bytes, h: str, hoje: date) -> None:
    c1, c2 = st.columns([3, 2])
    nome = c1.text_input("Qual é o alimento?", key="cam_nome", placeholder="ex.: tomate")
    qtd = c2.text_input("Quantidade", key="cam_qtd", placeholder="ex.: 3 unidades")
    if st.button("Analisar frescor", key="cam_analisar", type="primary", disabled=not nome.strip()):
        with st.spinner("Analisando a foto…"):
            try:
                res, trace = orch.analisar_foto(foto, nome.strip(), hoje)
                st.session_state.cam_resultado = {"hash": h, "nome": nome.strip(), "res": res, "trace": trace}
                feedback.registrar_analise(feedback.foto_id(foto), res.status, res.confianca,
                                           getattr(orch, "vision_version", None),
                                           sum(t.ms for t in trace))
            except FileNotFoundError:
                st.session_state.pop("cam_resultado", None)
                st.error("A análise automática de frescor não está disponível no momento.")
            except Exception:  # CLIP indisponível, imagem inválida etc.: o app não pode cair
                st.session_state.pop("cam_resultado", None)
                st.error("Não consegui analisar esta foto. Tente outra imagem mais nítida.")

    r = st.session_state.get("cam_resultado")
    if not r or r["hash"] != h:
        return
    res = r["res"]
    texto = md_escape(res.alerta)
    if res.status == "improprio_para_consumo":
        st.error(texto)
    elif res.sobe_prioridade:
        st.warning(texto)
    else:
        st.info(texto)
    m1, m2 = st.columns(2)
    m1.metric("Grau de confiança", f"{res.confianca:.0%}")
    m2.metric("Consumir até (estimativa)", res.data_estimada.strftime("%d/%m/%Y"))
    st.caption(f"Estimativa pela aparência (não substitui sua avaliação). {AVISO_SEGURANCA}")
    if res.precisa_revisao_humana:
        st.warning("Resultado incerto: confira o alimento pessoalmente antes de decidir.")

    if res.apto_para_consumo:
        existe = any(ingredient_key(i.name) == ingredient_key(r["nome"]) for i in pantry.items)
        rotulo = "Aumentar prioridade na despensa" if existe and res.sobe_prioridade else "Adicionar à despensa"
        if st.button(rotulo, key="cam_aplicar", type="primary", use_container_width=True):
            acao, item = aplicar_foto_na_despensa(pantry.items, r["nome"], res, qtd or "1 un")
            save()
            if acao == "adicionado":
                st.success(f"{md_escape(item.name)} entrou na despensa. Vá em **Despensa e receitas** "
                           "e clique em *Sugerir receitas*.")
            elif acao == "prioridade_aumentada":
                st.success(f"{md_escape(item.name)} agora tem maior prioridade na despensa e aparece primeiro nas sugestões.")
            elif res.sobe_prioridade:
                st.info("A despensa já tem este item com data igual ou mais próxima; nada mudou.")
            else:
                st.info("A despensa já tem este item e a foto não indicou urgência, então nada mudou. "
                        "Para registrar outra compra, adicione pela aba **Despensa e receitas**.")
    else:
        st.caption("A análise por foto pode errar: confira o alimento antes de jogar fora. Se ele já está na "
                   "despensa, use **Descartei** na lista, para o descarte não ser contado duas vezes.")
        if r.get("descartado"):
            st.success("Descarte registrado. Se for possível, aproveite na compostagem.")
        elif st.button("Registrar descarte", key="cam_descartar", use_container_width=True):
            pantry.discarded += 1
            save()
            r["descartado"] = True
            st.rerun()
    _correcao(foto, r, res.status)


def _correcao(foto: bytes, r: dict, status: str) -> None:
    """A pessoa diz como o alimento estava; vira dado rotulado para melhoria contínua."""
    if r.get("avaliado"):
        st.caption("Obrigado pela resposta! Ela ajuda a melhorar a análise de fotos.")
        return
    st.markdown("**Como o alimento estava de verdade?** (opcional)")
    st.caption("Sua resposta ajuda a melhorar o reconhecimento de alimentos no aplicativo.")
    c1, c2, c3 = st.columns(3)
    rotulo = None
    if c1.button("Estava fresco", key="cam_fb_fresco", use_container_width=True):
        rotulo = "fresco"
    if c2.button("Passando (usar logo)", key="cam_fb_semi", use_container_width=True):
        rotulo = "semi"
    if c3.button("Estava estragado", key="cam_fb_estragado", use_container_width=True):
        rotulo = "estragado"
    if rotulo:
        try:
            feedback.registrar_correcao(foto, status, rotulo)
        except OSError:
            st.warning("Não foi possível salvar sua resposta agora.")
            return
        r["avaliado"] = True
        st.rerun()


def _industrializado(pantry, save, foto: bytes, h: str, hoje: date) -> None:
    if st.button("Ler data de validade", key="cam_ler", type="primary"):
        with st.spinner("Lendo a data na embalagem…"):
            texto, motor = ocr_texto(foto)
        st.session_state.cam_ocr = {"hash": h, "texto": texto, "motor": motor,
                                    "res": escolher_validade(texto) if texto else None}
    ocr = st.session_state.get("cam_ocr")
    if ocr and ocr["hash"] != h:
        ocr = None
    sugerida = None
    if ocr is not None:
        if ocr["texto"] is None:
            st.info("Não consegui identificar a data na foto. Digite a validade manualmente abaixo.")
        else:
            res = ocr["res"]
            sugerida = res.sugerida
            st.markdown(f"**Resultado da leitura:** {md_escape(res.motivo)}  \n"
                        f"**Confiança:** {_CONFIANCA[res.confianca]}")
            if res.candidatas or ocr["texto"]:
                with st.expander("Ver detalhes da leitura da embalagem"):
                    if res.candidatas:
                        st.dataframe(pd.DataFrame([{"Tipo": _TIPOS[c.tipo], "Data": c.valor.strftime("%d/%m/%Y"),
                                                    "Trecho lido": c.texto} for c in res.candidatas]),
                                     hide_index=True, use_container_width=True)
                    st.text(ocr["texto"] or "(vazio)")

    st.markdown("**Confirme os dados antes de salvar**")
    with st.form(f"cam_confirma_{h[:8] if ocr else 'manual'}", clear_on_submit=True):
        c1, c2 = st.columns([3, 2])
        nome = c1.text_input("Alimento", placeholder="ex.: biscoito")
        qtd = c2.text_input("Quantidade", placeholder="ex.: 1 pacote")
        data = st.date_input("Data de validade", value=sugerida, format="DD/MM/YYYY",
                             min_value=date(2000, 1, 1), max_value=date(2099, 12, 31))
        if st.form_submit_button("Confirmar e salvar", type="primary", use_container_width=True):
            if not nome.strip():
                st.warning("Escreva o nome do alimento.")
            else:
                pantry.items.append(PantryItem(nome.strip(), qtd.strip(), data))
                save()
                msg = f"{md_escape(nome.strip())} salvo na despensa."
                if data is not None and data < hoje:
                    st.warning(msg + " Atenção: a data já passou, então o item aparece como vencido e fica "
                                     "fora das sugestões.")
                else:
                    st.success(msg)


def render_camera_tab(orch, pantry, save) -> None:
    hoje = date.today()
    st.subheader("Analisar alimento por foto")
    st.caption(AVISO_SEGURANCA)
    modo = st.radio("O que você vai fotografar?", [MODO_HORTIFRUTI, MODO_INDUSTRIALIZADO],
                    horizontal=True, key="cam_modo")
    foto = _foto()
    if foto is None:
        st.info("Envie uma foto ou use a câmera para começar.")
        return
    if not _imagem_valida(foto):
        st.error("Não consegui abrir este arquivo como imagem. Envie outra foto (JPG, PNG ou WebP).")
        return
    h = hashlib.sha256(foto).hexdigest()
    col_img, col_info = st.columns([4, 7], gap="large")
    with col_img:
        st.image(foto, use_container_width=True)
    with col_info:
        if modo == MODO_HORTIFRUTI:
            _hortifruti(orch, pantry, save, foto, h, hoje)
        else:
            _industrializado(pantry, save, foto, h, hoje)
