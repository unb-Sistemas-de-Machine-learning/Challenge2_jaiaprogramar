"""Agentes do ZeroDesperdício e o orquestrador que os coordena.

Sugestões: Despensa -> Restrições -> Receitas (recuperação híbrida + ranking) -> Explicação (LLM ou regras).
Perguntas: Roteador -> Documentos (Guia e cartilhas) e/ou Receitas -> Resposta com citação de página.
Cada agente registra o que fez no rastro (trace), que aparece na tela.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import date

from . import config, docs_answer, telemetry
from .docs_answer import Answer
from .explain import PROMPT_VERSION, Explanation, explain, prompt_hash
from .index import FastEmbedder, VectorIndex, read_manifest
from .ingredient_rules import STAPLES
from .llm import LLMClient, get_llm
from .pantry import PantryEntry, PantryItem, assess, split_expired
from .rag_config import RagConfig
from .ranking import RESTRICTION_GROUPS, LexicalIndex, Suggestion, rank
from .recipes import Recipe, load_recipes
from .router import Route, route


class DataNotReady(Exception):
    """Base ou índice ausentes/desatualizados. A mensagem diz como gerar."""


@dataclass(frozen=True)
class TraceStep:
    agent: str
    action: str
    detail: str
    ms: float


@dataclass
class Request:
    items: list[PantryItem]
    today: date
    restrictions: list[str] = field(default_factory=list)
    preference: str = ""
    assume_staples: bool = True
    top_n: int = 5


@dataclass
class Result:
    entries: list[PantryEntry]
    expired: list[PantryEntry]
    unknown: list[str]
    suggestions: list[Suggestion]
    removed_by_restrictions: int
    explanation: Explanation
    trace: list[TraceStep]
    message: str | None = None


def _fold(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


class _Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000


class PantryAgent:
    name = "Despensa"

    def __init__(self, known_keys: frozenset[str]):
        self.known_keys = known_keys

    def run(self, req: Request, trace: list[TraceStep]):
        with _Timer() as t:
            entries = assess(req.items, req.today)
            usable, expired = split_expired(entries)
            unknown = [e.item.name for e in usable if e.key not in self.known_keys]
        urgent = [e.item.name for e in usable if e.urgency >= 1 - 3 / 14]
        trace.append(TraceStep(self.name, "avaliou a validade (regras fixas)",
                               f"{len(usable)} utilizáveis, {len(expired)} vencidos, "
                               f"urgentes: {', '.join(urgent) or 'nenhum'}", t.ms))
        if unknown:
            trace.append(TraceStep(self.name, "itens sem receita na base", ", ".join(unknown), 0.0))
        return entries, usable, expired, unknown


class RestrictionsAgent:
    name = "Restrições"

    def run(self, req: Request, trace: list[TraceStep]) -> list[str]:
        active = [r.strip() for r in req.restrictions if r.strip()]
        groups = [r for r in active if r.lower().replace("ú", "u") in RESTRICTION_GROUPS]
        detail = ", ".join(active) if active else "nenhuma"
        if groups:
            detail += f" (grupos expandidos: {', '.join(groups)})"
        trace.append(TraceStep(self.name, "restrições ativas", detail, 0.0))
        return active


class RecipeAgent:
    name = "Receitas"

    def __init__(self, recipes: list[Recipe], vector: VectorIndex, lexical: LexicalIndex,
                 rag: RagConfig = RagConfig()):
        self.rag = rag
        self.by_id = {r.id: r for r in recipes}
        self.vector = vector
        self.lexical = lexical

    def run(self, req: Request, usable: list[PantryEntry], restrictions: list[str],
            trace: list[TraceStep]) -> tuple[list[Suggestion], int]:
        names = ", ".join(e.item.name for e in usable)
        query = (f"{req.preference.strip()}. " if req.preference.strip() else "") + f"Receita com: {names}"
        with _Timer() as t:
            sem = self.vector.search(query, self.rag.candidates_per_source)
            lex = self.lexical.search({e.key for e in usable}, self.rag.candidates_per_source)
            ids = list(dict.fromkeys([i for i, _ in sem] + [i for i, _ in lex]))
            ids = [i for i in ids if i in self.by_id]
            sims = self.vector.similarities(query, ids)
        trace.append(TraceStep(self.name, "recuperação híbrida",
                               f"{len(sem)} pela busca semântica + {len(lex)} por ingredientes = "
                               f"{len(ids)} candidatas", t.ms))
        weights = self.rag.preference_weights if req.preference.strip() else self.rag.weights
        with _Timer() as t:
            suggestions, removed = rank([(self.by_id[i], sims.get(i, 0.0)) for i in ids], usable,
                                        restrictions=restrictions,
                                        staples=STAPLES if req.assume_staples else frozenset(),
                                        weights=weights, top_n=req.top_n)
        trace.append(TraceStep(self.name, "ranking determinístico",
                               f"pesos cobertura {weights.coverage} · urgência {weights.urgency} · "
                               f"semântica {weights.semantic}; {removed} removidas por restrição; "
                               f"{len(suggestions)} sugeridas", t.ms))
        return suggestions, removed


def _zerar_uso(llm) -> None:
    """Se esta resposta não chamar o LLM, não pode herdar os tokens da anterior."""
    if llm is not None and hasattr(llm, "last_usage"):
        llm.last_usage = None


class ExplanationAgent:
    name = "Explicação"

    def __init__(self, llm: LLMClient | None):
        self.llm = llm

    def run(self, suggestions, entries, trace) -> Explanation:
        _zerar_uso(self.llm)
        with _Timer() as t:
            exp = explain(suggestions, entries, self.llm)
        if suggestions:  # LLMOps: um evento por explicação, sem dados da despensa
            telemetry.log_event({
                "origem": exp.source, "modelo": self.llm.name if self.llm else None,
                "prompt_versao": PROMPT_VERSION, "prompt_hash": prompt_hash(),
                "motivo": exp.reason, "erro": exp.error, "ms": round(t.ms, 1), "n_sugestoes": len(suggestions),
                **(getattr(self.llm, "last_usage", None) or {}),
            })
        detail = f"redigida por {'LLM (' + self.llm.name + ')' if exp.source == 'llm' else 'regras'}"
        if exp.error:
            detail += f" — LLM falhou: {exp.error}"
        trace.append(TraceStep(self.name, "explicação", detail, t.ms))
        return exp


@dataclass
class AskResult:
    question: str
    route: Route
    hits: list  # list[docs_index.Hit]
    suggestions: list[Suggestion]
    answer: Answer
    trace: list[TraceStep]
    docs_warning: str | None = None


class RouterAgent:
    name = "Roteador"

    def __init__(self, known_foods: frozenset[str]):
        self.known_foods = known_foods

    def run(self, question: str, trace: list[TraceStep], alert: bool = False) -> Route:
        with _Timer() as t:
            r = route(question, self.known_foods, alert=alert)
        foods = f"; alimentos: {', '.join(r.foods)}" if r.foods else ""
        trace.append(TraceStep(self.name, f"bases: {' + '.join(r.bases)}", r.reason + foods, t.ms))
        return r


class DocsAgent:
    name = "Documentos"

    def __init__(self, index):
        self.index = index

    def run(self, question: str, k: int, trace: list[TraceStep]) -> list:
        with _Timer() as t:
            hits = self.index.search(question, k)
        trace.append(TraceStep(self.name, "busca híbrida (embeddings + BM25 + título)",
                               "; ".join(h.citation for h in hits) or "nenhum trecho", t.ms))
        return hits


class AnswerAgent:
    name = "Resposta"

    def __init__(self, llm: LLMClient | None):
        self.llm = llm

    def run(self, question: str, hits: list, suggestions: list[Suggestion], trace: list[TraceStep]) -> Answer:
        _zerar_uso(self.llm)
        with _Timer() as t:
            ans = docs_answer.answer(question, hits, suggestions, self.llm)
        telemetry.log_event({  # LLMOps: uma linha por pergunta, sem o texto da pergunta
            "tipo": "pergunta", "origem": ans.source, "modelo": self.llm.name if self.llm else None,
            "prompt_versao": docs_answer.PROMPT_VERSION, "prompt_hash": docs_answer.prompt_hash(),
            "motivo": ans.reason, "erro": ans.error, "ms": round(t.ms, 1), "n_trechos": len(hits),
            "n_sugestoes": len(suggestions),
            **(getattr(self.llm, "last_usage", None) or {}),
        })
        detail = f"redigida por {'LLM (' + self.llm.name + ')' if ans.source == 'llm' else 'regras'}"
        if ans.error:
            detail += f" — {ans.error}"
        trace.append(TraceStep(self.name, "resposta com citação de página", detail, t.ms))
        return ans


class Orchestrator:
    def __init__(self, recipes: list[Recipe], vector: VectorIndex, llm: LLMClient | None,
                 rag: RagConfig = RagConfig(), docs=None, vision=None):
        self.rag = rag
        self._docs = docs  # índice de documentos; aberto só no primeiro uso
        self._docs_error: str | None = None
        self.docs_weights: dict[str, float] | None = None  # pesos da versão em produção; None = do código
        self.docs_k: int | None = None                     # trechos por resposta, idem
        self._vision = vision  # Agente de Visão; criado só no primeiro uso (carrega o CLIP)
        self.vision_model_path = None  # classificador da versão em produção; None = o do repositório
        self.recipes = recipes
        self.lexical = LexicalIndex(recipes)
        self.llm = llm
        self.pantry_agent = PantryAgent(self.lexical.known_keys)
        self.restrictions_agent = RestrictionsAgent()
        self.recipe_agent = RecipeAgent(recipes, vector, self.lexical, rag)
        self.explanation_agent = ExplanationAgent(llm)
        self.router_agent = RouterAgent(self.lexical.known_keys - STAPLES)
        self.answer_agent = AnswerAgent(llm)

    def handle(self, req: Request) -> Result:
        trace: list[TraceStep] = []
        entries, usable, expired, unknown = self.pantry_agent.run(req, trace)
        if not usable:
            msg = ("Todos os itens cadastrados estão vencidos. Descarte-os com segurança e cadastre o que "
                   "você tem dentro da validade." if expired else
                   "A despensa está vazia. Cadastre alguns alimentos (ou use 'Carregar exemplo').")
            return Result(entries, expired, unknown, [], 0, Explanation(msg, "regras"), trace, msg)
        restrictions = self.restrictions_agent.run(req, trace)
        suggestions, removed = self.recipe_agent.run(req, usable, restrictions, trace)
        exp = self.explanation_agent.run(suggestions, usable, trace)
        msg = None if suggestions else exp.text
        return Result(entries, expired, unknown, suggestions, removed, exp, trace, msg)

    def analisar_foto(self, imagem, nome: str, hoje=None):
        """Foto de fruta ou hortaliça -> (VisionResult, rastro). Só avalia aparência; não atesta segurança."""
        if self._vision is None:
            from .vision.agent import VisionAgent  # import tardio: evita carregar o CLIP sem necessidade
            from .vision.train_classifier import FreshnessClassifierService
            caminho = getattr(self, "vision_model_path", None)
            self._vision = VisionAgent(FreshnessClassifierService(model_path=caminho) if caminho else None)
        trace: list = []
        return self._vision.run_trace(imagem, trace, nome, hoje), trace

    def docs_index(self):
        """Índice de documentos ou None (com o motivo em `docs_error`). Nunca lança."""
        if self._docs is None and self._docs_error is None:
            try:
                from .docs_index import open_index
                self._docs = open_index(self.recipe_agent.vector.embedder)
            except Exception as e:  # noqa: BLE001 - sem base de documentos o app segue com receitas
                self._docs_error = str(e)
        pesos = getattr(self, "docs_weights", None)
        if self._docs is not None and pesos:
            self._docs.weights = pesos
        return self._docs

    @property
    def docs_error(self) -> str | None:
        return self._docs_error

    def ask(self, question: str, items: list[PantryItem] = (), today: date | None = None, *,
            alert: bool = False, k: int | None = None, top_n: int = 3, restrictions: list[str] = (),
            assume_staples: bool = True) -> AskResult:
        """Pergunta livre (ou alerta de frescor): o roteador escolhe as bases e a resposta cita a página."""
        today = today or date.today()
        k = k or getattr(self, "docs_k", None) or 4
        trace: list[TraceStep] = []
        r = self.router_agent.run(question, trace, alert=alert)
        hits, warning = [], None
        if r.docs:
            idx = self.docs_index()
            if idx is None:
                warning = f"Base de documentos indisponível: {self._docs_error}"
                trace.append(TraceStep(DocsAgent.name, "base indisponível", self._docs_error or "", 0.0))
            else:
                hits = DocsAgent(idx).run(question, k, trace)
        suggestions: list[Suggestion] = []
        if r.recipes:
            suggestions = self._recipes_for(r, list(items), today, top_n, list(restrictions),
                                            assume_staples, question, trace)
        ans = self.answer_agent.run(question, hits, suggestions, trace)
        return AskResult(question, r, hits, suggestions, ans, trace, warning)

    def _recipes_for(self, r: Route, items: list[PantryItem], today: date, top_n: int,
                     restrictions: list[str], assume_staples: bool, question: str,
                     trace: list[TraceStep]) -> list[Suggestion]:
        # O alimento da pergunta entra como "vence hoje": é ele que a receita precisa aproveitar.
        have = {e.key for e in assess(items, today)}
        extra = [PantryItem(f, "", today) for f in r.foods if f not in have]
        pool = items + extra
        if not pool:
            trace.append(TraceStep(RecipeAgent.name, "sem alimentos", "a pergunta não cita alimento e a "
                                   "despensa está vazia", 0.0))
            return []
        entries = assess(pool, today)
        usable, _ = split_expired(entries)
        pref = f"receita de {' e '.join(r.foods)}" if r.foods else question
        req = Request(items=pool, today=today, restrictions=restrictions, assume_staples=assume_staples,
                      top_n=top_n * 4 if r.foods else top_n, preference=pref)
        suggestions, _ = self.recipe_agent.run(req, usable, restrictions, trace)
        if r.foods:  # receitas em que o alimento é o principal (está no título) vêm primeiro
            suggestions = [s for s in suggestions if any(e.key in r.foods for e in s.used)] or suggestions
            in_title = lambda s: any(f in _fold(s.recipe.title) for f in r.foods)  # noqa: E731
            suggestions = sorted(suggestions, key=lambda s: not in_title(s))[:top_n]
        return suggestions


def alert_question(item_name: str) -> str:
    """Pergunta montada para um item com alerta de frescor (câmera) ou perto de vencer."""
    return f"Alerta de frescor: {item_name} começando a estragar. Como conservar e o que fazer com {item_name}?"


def check_data_ready() -> dict:
    """Confere base e índice; devolve o manifesto do índice ou lança `DataNotReady`."""
    rp = config.recipes_path()
    if not rp.exists():
        raise DataNotReady("A base de receitas ainda não foi gerada.")
    manifest = read_manifest(config.index_dir())
    if manifest is None:
        raise DataNotReady("O índice vetorial ainda não foi gerado.")
    if manifest.get("recipes_sha256") != hashlib.sha256(rp.read_bytes()).hexdigest():
        raise DataNotReady("O índice vetorial é de outra versão da base; gere o índice de novo.")
    return manifest


def load_orchestrator(rag: RagConfig | None = None, *, manifest: dict | None = None) -> Orchestrator:
    """Monta o orquestrador. Com `manifest` (já conferido por quem chama) não refaz `check_data_ready`."""
    rag = rag or RagConfig()
    if manifest is None:
        manifest = check_data_ready()
    indexed = manifest.get("model")
    if indexed and indexed != rag.embedding_model:
        raise DataNotReady(f"O índice foi gerado com {indexed}, mas a configuração usa {rag.embedding_model}; "
                           "gere o índice de novo.")
    recipes = load_recipes(config.recipes_path())
    vector = VectorIndex(config.index_dir(), FastEmbedder(rag.embedding_model))
    return Orchestrator(recipes, vector, get_llm(), rag)
