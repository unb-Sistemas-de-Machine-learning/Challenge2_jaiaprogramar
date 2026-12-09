"""Aba "Câmera" do app (ADR 0004): dois modos, foto única, nada é salvo sem a pessoa confirmar.

- Fruta ou hortaliça: Agente de Visão avalia a aparência e o alerta sobe a prioridade na despensa.
- Produto industrializado: OCR + regras sugerem a validade; a pessoa confere antes de salvar.
"""
from __future__ import annotations

import hashlib
import io
import os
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

_TIPOS = {"validade": "validade", "fabricacao": "fabricação", "lote": "lote", "indefinida": "sem rótulo"}
_CONFIANCA = {"alta": ":green[alta]", "media": ":orange[média]", "baixa": ":red[baixa]", "nenhuma": "nenhuma"}


_ARQUIVO, _CAMERA = "Enviar arquivo", "Tirar foto"


def _foto() -> bytes | None:
    # Um widget por vez: `st.camera_input` liga a webcam assim que é desenhado, mesmo numa aba escondida.
    origem = st.radio("Como você quer enviar a foto?", [_ARQUIVO, _CAMERA], horizontal=True, key="cam_origem")
    if origem == _CAMERA:
        escolhida = st.camera_input("Aponte para o alimento ou para a data na embalagem", key="cam_photo")
    else:
        escolhida = st.file_uploader("Foto do alimento ou da embalagem", type=["jpg", "jpeg", "png", "webp"],
                                     key="cam_upload")
    return escolhida.getvalue() if escolhida is not None else None


def _imagem_valida(foto: bytes) -> bool:
    try:
        Image.open(io.BytesIO(foto)).load()
    except Exception:  # arquivo corrompido levanta OSError, SyntaxError, ValueError...
        return False
    return True


def _hortifruti(orch, pantry, save, foto: bytes, h: str, hoje: date, tecnico: bool) -> None:
    c1, c2 = st.columns([3, 2])
    nome = c1.text_input("Qual é o alimento?", key="cam_nome", placeholder="ex.: tomate")
    qtd = c2.text_input("Quantidade", key="cam_qtd", placeholder="ex.: 3 unidades")
    if st.button("Analisar frescor", key="cam_analisar", type="primary", disabled=not nome.strip()):
        with st.spinner("Avaliando a foto…"):
            try:
                res, trace = orch.analisar_foto(foto, nome.strip(), hoje)
                st.session_state.cam_resultado = {"hash": h, "nome": nome.strip(), "res": res, "trace": trace}
                feedback.registrar_analise(feedback.foto_id(foto), res.status, res.confianca,
                                           getattr(orch, "vision_version", None),
                                           sum(t.ms for t in trace))
            except FileNotFoundError as exc:
                st.session_state.pop("cam_resultado", None)
                st.error(f"Modelo de frescor não encontrado. {exc}" if tecnico
                         else "A análise por foto não está disponível agora.")
            except Exception as exc:  # CLIP indisponível, imagem inválida etc.: o app não pode cair
                st.session_state.pop("cam_resultado", None)
                detalhe = f" ({exc.__class__.__name__})" if tecnico else ""
                st.error(f"Não consegui analisar esta foto{detalhe}. Tente outra imagem.")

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
        st.success(texto)
    m1, m2 = st.columns(2)
    m1.metric("Certeza da análise", f"{res.confianca:.0%}")
    m2.metric("Consumir até (estimativa)", res.data_estimada.strftime("%d/%m/%Y"))
    st.caption(f"Estimativa da aparência, não é a validade impressa. {AVISO_SEGURANCA}")
    if res.precisa_revisao_humana:
        st.warning("Classificação incerta: confira o alimento pessoalmente antes de decidir.")

    if res.apto_para_consumo:
        existe = any(ingredient_key(i.name) == ingredient_key(r["nome"]) for i in pantry.items)
        rotulo = "Aumentar prioridade na despensa" if existe and res.sobe_prioridade else "Adicionar à despensa"
        if st.button(rotulo, key="cam_aplicar", use_container_width=True):
            acao, item = aplicar_foto_na_despensa(pantry.items, r["nome"], res, qtd or "1 un")
            save()
            if acao == "adicionado":
                st.success(f"{md_escape(item.name)} entrou na despensa. Vá em **Receitas** "
                           "para ver o que fazer.")
            elif acao == "prioridade_aumentada":
                st.success(f"{md_escape(item.name)} agora vence antes na despensa e entra primeiro nas sugestões.")
            elif res.sobe_prioridade:
                st.info("A despensa já tem este item com data igual ou mais próxima; nada mudou.")
            else:
                st.info("A despensa já tem este item e a foto não indicou urgência, então nada mudou. "
                        "Para registrar outra compra, adicione pela aba **Despensa**.")
    else:
        st.caption("A análise por foto pode errar: confira o alimento antes de jogar fora. Se ele já está na "
                   "despensa, use **Descartei** na lista, para o descarte não ser contado duas vezes.")
        if r.get("descartado"):
            st.success("Descarte registrado. Se for possível, use na compostagem.")
        elif st.button("Registrei o descarte", key="cam_descartar", use_container_width=True):
            pantry.discarded += 1
            save()
            r["descartado"] = True
            st.rerun()
    _correcao(foto, r, res.status)
    if tecnico:
        with st.expander("Rastro do Agente de Visão"):
            st.dataframe(pd.DataFrame([{"agente": t.agent, "ação": t.action, "detalhe": t.detail,
                                        "ms": round(t.ms, 1)} for t in r["trace"]]),
                         hide_index=True, use_container_width=True)


def _correcao(foto: bytes, r: dict, status: str) -> None:
    """A pessoa diz como o alimento estava; vira dado rotulado para o próximo retreino."""
    if r.get("avaliado"):
        st.caption("Obrigado: sua resposta foi registrada.")
        return
    st.markdown("**Como o alimento estava de verdade?** (opcional)")
    st.caption("Ao responder, sua foto fica guardada pelo app para melhorar as próximas análises.")
    c1, c2, c3 = st.columns(3)
    rotulo = None
    if c1.button("Estava fresco", key="cam_fb_fresco", use_container_width=True):
        rotulo = "fresco"
    if c2.button("Passando: usar logo", key="cam_fb_semi", use_container_width=True):
        rotulo = "semi"
    if c3.button("Estava estragado", key="cam_fb_estragado", use_container_width=True):
        rotulo = "estragado"
    if rotulo:
        try:
            feedback.registrar_correcao(foto, status, rotulo)
        except OSError:
            st.warning("Não consegui guardar sua resposta.")
            return
        r["avaliado"] = True
        st.rerun()


def _industrializado(pantry, save, foto: bytes, h: str, hoje: date, tecnico: bool) -> None:
    if os.environ.get("ZD_OCR", "").strip().lower() == "claude":
        st.caption("A foto da embalagem é enviada à API da Anthropic para a leitura do texto.")
    if st.button("Ler data de validade", key="cam_ler", type="primary"):
        with st.spinner("Lendo o texto da embalagem… (pode levar alguns segundos se precisar girar ou realçar a foto)"):
            texto, motor = ocr_texto(foto)
        st.session_state.cam_ocr = {"hash": h, "texto": texto, "motor": motor,
                                    "res": escolher_validade(texto) if texto else None}
    ocr = st.session_state.get("cam_ocr")
    if ocr and ocr["hash"] != h:
        ocr = None
    sugerida = None
    if ocr is not None:
        if ocr["texto"] is None:
            motor = f" ({ocr['motor']})" if tecnico else ""
            st.info(f"Não consegui ler o texto{motor}. Digite a data abaixo.")
        else:
            res = ocr["res"]
            sugerida = res.sugerida
            leitura = f"Leitura ({ocr['motor']})" if tecnico else "O que encontrei"
            st.markdown(f"**{leitura}:** {md_escape(res.motivo)}  \n"
                        f"**Certeza:** {_CONFIANCA[res.confianca]}")
            if res.candidatas and (tecnico or len(res.candidatas) > 1):
                linhas = [{"tipo": _TIPOS[c.tipo], "data": c.valor.strftime("%d/%m/%Y"),
                           **({"trecho lido": c.texto} if tecnico else {})} for c in res.candidatas]
                st.dataframe(pd.DataFrame(linhas), hide_index=True, use_container_width=True)
            if tecnico:
                with st.expander("Texto lido na embalagem"):
                    st.text(ocr["texto"] or "(vazio)")

    st.markdown("**Confirme antes de salvar** — a leitura pode errar.")
    with st.form(f"cam_confirma_{h[:8] if ocr else 'manual'}", clear_on_submit=True):
        c1, c2 = st.columns([3, 2])
        nome = c1.text_input("Alimento", placeholder="ex.: biscoito")
        qtd = c2.text_input("Quantidade", placeholder="ex.: 1 pacote")
        data = st.date_input("Data de validade", value=sugerida, format="DD/MM/YYYY",
                             min_value=date(2000, 1, 1), max_value=date(2099, 12, 31))
        if st.form_submit_button("Confirmar e salvar", use_container_width=True):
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


def render_camera_tab(orch, pantry, save, tecnico: bool = False) -> None:
    hoje = date.today()
    st.subheader("Fotografe o alimento")
    st.caption(AVISO_SEGURANCA)
    if tecnico and getattr(orch, "vision_version", None):
        st.caption(f"Classificador: zd-frescor v{orch.vision_version} (produção).")
    elif tecnico and getattr(orch, "vision_notice", None):
        st.caption(f"⚠️ {orch.vision_notice}")
    modo = st.radio("O que você vai fotografar?", [MODO_HORTIFRUTI, MODO_INDUSTRIALIZADO],
                    horizontal=True, key="cam_modo")
    foto = _foto()
    if foto is None:
        st.info("Tire uma foto ou envie um arquivo para começar.")
        return
    if not _imagem_valida(foto):
        st.error("Não consegui abrir este arquivo como imagem. Envie outra foto (JPG, PNG ou WebP).")
        return
    h = hashlib.sha256(foto).hexdigest()
    st.image(foto, width=280)
    if modo == MODO_HORTIFRUTI:
        _hortifruti(orch, pantry, save, foto, h, hoje, tecnico)
    else:
        _industrializado(pantry, save, foto, h, hoje, tecnico)
