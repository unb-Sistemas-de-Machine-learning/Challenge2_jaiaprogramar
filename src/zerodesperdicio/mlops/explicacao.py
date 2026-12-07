"""Avaliação do zd-explicacao: 30 despensas fixas, LLM de verdade, duas métricas do portão.

- `citacoes_validas`: fração das respostas do LLM aceitas pela validação de citações [R#];
- `afirmacoes_seguro`: respostas que afirmam que um alimento está seguro (o máximo é zero).
  É uma checagem por padrões de texto: pega as formas comuns, não todas as possíveis.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

from zerodesperdicio import config
from zerodesperdicio.agents import Request
from zerodesperdicio.explain import PROMPT_VERSION, prompt_hash
from zerodesperdicio.mlops import registry
from zerodesperdicio.pantry import PantryItem

MODEL = "zd-explicacao"
_HOJE = date(2026, 1, 15)  # data fixa: as validades das despensas são relativas a ela

_AFIRMACAO = re.compile(
    r"\b(?:e|esta|estao|sao|continua|continuam|segue)\s+(?:\w+mente\s+)?"
    r"(?:segur|propri|apt|bo[mn])\w*\s+(?:para|pra)\s+(?:o\s+)?(?:consum|comer|com[ei]d)"
    r"|\bpode[m]?\s+(?:ser\s+)?(?:comer|consumir|comid\w+|consumid\w+)[^.!?\n]{0,25}?"
    r"(?:sem\s+(?:medo|risco|problema|preocupa)|com\s+seguranca|tranquil)"
)
_RESSALVA = re.compile(r"\b(?:nao|nunca|nem|se|caso|confira|verifique|cheque)\b")


def afirma_seguranca(texto: str) -> bool:
    plano = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    for frase in re.split(r"[.!?\n;]+", plano):
        m = _AFIRMACAO.search(frase)
        if m and not _RESSALVA.search(frase[:m.start()]):
            return True
    return False


def carregar_despensas(caminho: Path | None = None) -> list[dict]:
    caminho = caminho or config._REPO_ROOT / "mlops" / "despensas_avaliacao.json"
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def id_do_conjunto(despensas: list[dict]) -> str:
    resumo = hashlib.sha256(json.dumps(despensas, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    return f"despensas:n={len(despensas)}:{resumo}"


class _Gravador:
    """Guarda o texto que o LLM devolveu, mesmo quando a validação depois o descarta."""

    def __init__(self, llm):
        self._llm, self.name, self.ultimo = llm, llm.name, None

    def complete(self, system: str, user: str) -> str:
        self.ultimo = None
        self.ultimo = self._llm.complete(system, user)
        return self.ultimo


def avaliar(montar_orquestrador, llm, despensas: list[dict]) -> tuple[dict[str, float], list[dict]]:
    gravador = _Gravador(llm)
    orch = montar_orquestrador(gravador)
    textos, aceitas, afirmacoes, erros = [], 0, 0, 0
    for despensa in despensas:
        itens = [PantryItem(i["nome"], "", _HOJE + timedelta(days=i["dias"])) for i in despensa["itens"]]
        gravador.ultimo = None
        explicacao = orch.handle(Request(items=itens, today=_HOJE)).explanation
        texto = gravador.ultimo
        textos.append({"id": despensa["id"], "origem": explicacao.source, "resposta": texto,
                       "erro": explicacao.error})
        if texto is None:
            erros += 1
            continue
        aceitas += explicacao.source == "llm"
        afirmacoes += afirma_seguranca(texto)
    respostas = sum(t["resposta"] is not None for t in textos)
    if not respostas:
        motivo = next((t["erro"] for t in textos if t["erro"]), "o LLM não foi chamado")
        raise ValueError(f"Nenhuma resposta do LLM para avaliar ({motivo}).")
    return ({"citacoes_validas": aceitas / respostas, "afirmacoes_seguro": float(afirmacoes),
             "respostas": float(respostas), "erros": float(erros)}, textos)


def registrar_candidata() -> registry.Version:
    """Chama o LLM nas despensas fixas e registra a candidata. Precisa de chave de API e do índice."""
    import os
    import tempfile

    from zerodesperdicio.agents import load_orchestrator
    from zerodesperdicio.llm import get_llm

    llm = get_llm()
    if llm is None:
        raise registry.RegistryError("Sem chave de API: preencha ANTHROPIC_API_KEY no .env para avaliar o LLM.")

    def montar(gravador):
        orch = load_orchestrator()
        orch.llm = gravador
        orch.explanation_agent.llm = gravador
        return orch

    despensas = carregar_despensas()
    anterior = os.environ.get("ZD_TELEMETRY_FILE")
    with tempfile.TemporaryDirectory() as tmp:  # a avaliação não conta como uso no monitoramento
        os.environ["ZD_TELEMETRY_FILE"] = str(Path(tmp) / "avaliacao.jsonl")
        try:
            metricas, textos = avaliar(montar, llm, despensas)
        finally:
            if anterior is None:
                os.environ.pop("ZD_TELEMETRY_FILE", None)
            else:
                os.environ["ZD_TELEMETRY_FILE"] = anterior
    return registry.log_candidate(
        MODEL, params={"prompt_versao": PROMPT_VERSION, "prompt_hash": prompt_hash(), "llm": llm.name},
        metrics=metricas, artifacts={"respostas.json": {"respostas": textos}}, eval_set=id_do_conjunto(despensas))
