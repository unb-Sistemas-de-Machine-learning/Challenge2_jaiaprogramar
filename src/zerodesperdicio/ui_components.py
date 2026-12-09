"""Peças visuais da despensa (ADR 0012): texto de prazo, ícone de status e HTML do "pote" etiquetado.

Funções puras, sem Streamlit, para poder testar sem abrir o app. Todo texto vindo da pessoa passa por
`html.escape`, porque o HTML do pote é desenhado com `unsafe_allow_html`.
"""
from __future__ import annotations

from html import escape

from .pantry import ExpiryStatus, PantryEntry

STATUS_ICON = {
    ExpiryStatus.EXPIRED: "⛔",
    ExpiryStatus.TODAY: "🔴",
    ExpiryStatus.SOON: "🟠",
    ExpiryStatus.OK: "🟢",
    ExpiryStatus.UNKNOWN: "⚪",
}


def texto_prazo(entry: PantryEntry) -> str:
    """"vencido", "vence hoje", "vence em 2 dias"... (o texto que a lista da despensa sempre mostrou)."""
    if entry.days_left is None or entry.days_left <= 0:
        return entry.status.value
    plural = "" if entry.days_left == 1 else "s"
    return f"vence em {entry.days_left} dia{plural}"


def chave_pote(entry: PantryEntry, posicao: int) -> str:
    """Chave do container do pote. O status entra na chave para o CSS poder pintar vencidos e urgentes."""
    return f"pote_{entry.status.name.lower()}_{posicao}"


def pote_html(entry: PantryEntry) -> str:
    """Nome, quantidade e prazo de um alimento (sem emoji: o estado vai no texto e na barra do cartão)."""
    item = entry.item
    quantidade = f'<div class="zd-qtd">{escape(item.quantity)}</div>' if item.quantity else ""
    alerta = f" · 📷 {escape(item.alerta)}" if getattr(item, "alerta", "") else ""
    return (f'<div class="zd-etiqueta">{escape(item.name)}</div>'
            f"{quantidade}"
            f'<div class="zd-prazo">{escape(texto_prazo(entry))}{alerta}</div>')
