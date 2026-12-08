"""Agente roteador (ADR 0006): em qual base buscar — receitas, documentos ou as duas.

Regras fixas, não LLM (mesma linha do ADR 0002): a decisão é barata, explicável e testável, e o
conjunto eval/router_questions.jsonl mede o acerto. A pergunta típica de cada base:

- receitas: "o que posso fazer com abobrinha e ovos?", "uma sobremesa com banana"
- documentos: "como guardar alface?", "lavar com vinagre mata os micróbios?"
- as duas: um alimento que está se perdendo ("o tomate está ficando mole, o que eu faço?"):
  as cartilhas dizem o que fazer e as receitas dão um destino para ele. O alerta de frescor
  da câmera cai sempre aqui.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

RECEITAS = "receitas"
DOCUMENTOS = "documentos"
BASES = (RECEITAS, DOCUMENTOS)


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def _rx(*patterns: str) -> re.Pattern:
    return re.compile("|".join(rf"\b(?:{p})\b" for p in patterns))


# Pedido de receita ou de uso na cozinha.
_RECIPE = _rx(
    r"receitas?", r"pratos?", r"sobremesas?", r"ideias?", r"sugest\w*", r"cardapio",
    r"(?:o )?que (?:eu )?(?:posso|da para|da pra|consigo|devo) (?:fazer|preparar|cozinhar)(?! com (?:ele|ela)s?\b(?! na| no))",
    r"(?:fazer|preparar|cozinhar) (?:com|algo|um|uma)", r"(?:da para|da pra|como|quero) (?:fazer|preparar)", r"usar (?:o|a|os|as|meu|minha|meus|minhas) .{1,30} em",
    r"bolo|torta|sopa|salada|suco|vitamina|omelete|farofa|refogado|doce|geleia",
)
# Conservação, higiene, segurança, rótulo, alimentação saudável: as cartilhas e o Guia.
_DOCS = _rx(
    r"guard\w*", r"armazen\w*", r"conserv\w*", r"congel\w*", r"geladeira", r"freezer", r"dur(?:a|am|ar)",
    r"aguent\w*", r"estrag\w*", r"mole", r"murch\w*", r"mof\w*", r"amarel\w*", r"machuc\w*",
    r"higieniz\w*", r"lav(?:ar|o|a)", r"vinagre", r"agua sanitaria", r"micro\w*", r"rotulo", r"ultraprocessad\w*",
    r"guia", r"saudave\w*", r"escolher", r"posso comer", r"ainda da", r"estufad\w*", r"sobr(?:a|ou|aram)",
    r"aproveit\w*", r"jogar fora", r"desperdic\w*", r"amadurec\w*", r"maduro|madura", r"talos?|cascas?",
    r"promoc\w*", r"quantos dias|quanto tempo", r"validade", r"vencid\w*",
)
# O alimento está se perdendo: vale saber o que fazer E ter uma receita para usá-lo logo.
_AT_RISK = _rx(
    r"ficando (?:mole|dur[oa]s?|murch[oa]s?|velh[oa]s?|passad[oa]s?)", r"amolec\w*", r"(?:comecando|comecou) a estragar", r"estragando", r"murchando",
    r"passando do ponto", r"(?:muito|bem) madur[oa]s?", r"maduro demais|madura demais",
    r"amadureceram todas?", r"vai estragar", r"perto de vencer", r"vencendo",
)


@dataclass(frozen=True)
class Route:
    bases: tuple[str, ...]
    foods: tuple[str, ...]
    reason: str

    @property
    def recipes(self) -> bool:
        return RECEITAS in self.bases

    @property
    def docs(self) -> bool:
        return DOCUMENTOS in self.bases


def find_foods(question: str, known_foods: frozenset[str]) -> tuple[str, ...]:
    """Alimentos citados na pergunta, pela chave canônica dos ingredientes (tomates -> tomate)."""
    from .ingredients import ingredient_key

    words = re.findall(r"[a-zà-ú]+", question.lower())
    found: list[str] = []
    for i in range(len(words)):
        for n in (2, 1):  # "batata doce" antes de "batata"
            if i + n > len(words):
                continue
            key = ingredient_key(" ".join(words[i:i + n]))
            if key in known_foods and key not in found:
                found.append(key)
                break
    return tuple(found)


def route(question: str, known_foods: frozenset[str] = frozenset(), *, alert: bool = False) -> Route:
    """Decide as bases. `alert=True` vem do alerta de frescor (câmera ou validade): sempre as duas."""
    q = _fold(question)
    foods = find_foods(question, known_foods)
    if alert:
        return Route(BASES, foods, "alerta de frescor: o que fazer com o item e receitas que o usem")
    at_risk, wants_recipe, wants_docs = bool(_AT_RISK.search(q)), bool(_RECIPE.search(q)), bool(_DOCS.search(q))
    if at_risk:
        return Route(BASES, foods, "alimento se perdendo: orientação das cartilhas e receitas para usá-lo")
    if wants_recipe and wants_docs:
        return Route(BASES, foods, "pede receita e orientação de conservação")
    if wants_recipe:
        return Route((RECEITAS,), foods, "pedido de receita")
    if wants_docs:
        return Route((DOCUMENTOS,), foods, "conservação, higiene ou alimentação saudável")
    if foods:
        return Route((RECEITAS,), foods, "cita alimentos sem pedir orientação: sugerir receitas")
    return Route((DOCUMENTOS,), foods, "pergunta geral: Guia Alimentar e cartilhas")
