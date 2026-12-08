"""LLMOps: registro de cada explicação e resumo para o monitoramento.

Cada explicação com sugestões vira uma linha em `data/telemetry/llm_calls.jsonl` (local, fora do
git): quando, origem (llm/regras), modelo, versão e hash do prompt, motivo do fallback, erro,
tempo e nº de sugestões. Nada da despensa da pessoa é gravado (nomes, quantidades, datas).

Gravar nunca derruba o app: falha de disco é ignorada.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone

from . import config

# motivos em que o LLM foi chamado e a resposta não foi usada
_BLOCKED = ("sem_citacao", "citacao_inexistente", "afirmou_seguro")
_NO_CALL = ("sem_llm", "sem_sugestoes", "sem_trechos")


# US$ por milhão de tokens (entrada, saída), preço de tabela da documentação da Anthropic em 07/12/2026.
# Estimativa: não considera cache nem troca de modelo pelo servidor.
PRECOS = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0)}


def custo_estimado(events: list[dict]) -> dict:
    """Custo das chamadas com tokens registrados. `usd` é None quando não há nenhuma com preço conhecido."""
    total, chamadas, sem_preco = 0.0, 0, 0
    for e in events:
        entrada, saida = e.get("tokens_entrada"), e.get("tokens_saida")
        if not isinstance(entrada, int) or not isinstance(saida, int):
            continue
        preco = PRECOS.get(e.get("modelo"))
        if preco is None:
            sem_preco += 1
            continue
        total += (entrada * preco[0] + saida * preco[1]) / 1_000_000
        chamadas += 1
    return {"usd": total if chamadas else None, "chamadas": chamadas, "sem_preco": sem_preco}


def log_event(event: dict) -> None:
    entry = {"quando": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
    try:
        path = config.telemetry_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass  # o monitoramento nunca derruba o app


def read_events(limit: int | None = None) -> list[dict]:
    try:
        lines = config.telemetry_file().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            events.append(e)
    return events[-limit:] if limit else events


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def _rate(part: int, total: int) -> float | None:
    return part / total if total else None


def summarize(events: list[dict]) -> dict:
    calls = [e for e in events if e.get("motivo") not in _NO_CALL]
    accepted = [e for e in calls if e.get("origem") == "llm"]
    blocked = [e for e in calls if e.get("motivo") in _BLOCKED]
    return {
        "explicacoes": len(events),
        "chamadas_llm": len(calls),
        "respostas_aceitas": len(accepted),
        "barradas_por_citacao": len(blocked),
        "recusas": sum(1 for e in calls if e.get("motivo") == "recusa"),
        "erros": sum(1 for e in calls if e.get("motivo") == "erro_llm"),
        "taxa_barradas": _rate(len(blocked), len(calls)),
        "taxa_fallback": _rate(len(calls) - len(accepted), len(calls)),
        "p95_ms_llm": _p95([float(e["ms"]) for e in calls if isinstance(e.get("ms"), (int, float))]),
        **{k: sum(e[k] for e in calls if isinstance(e.get(k), int)) for k in ("tokens_entrada", "tokens_saida")},
    }


def by_prompt_version(events: list[dict]) -> list[dict]:
    """Uma linha por versão do prompt: compara versões (uma versão nova está alucinando mais?)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        groups[str(e.get("prompt_versao", "?"))].append(e)
    rows = []
    for version, evs in sorted(groups.items()):
        s = summarize(evs)
        rows.append({"prompt_versao": version, "chamadas_llm": s["chamadas_llm"],
                     "respostas_aceitas": s["respostas_aceitas"], "taxa_barradas": s["taxa_barradas"],
                     "taxa_fallback": s["taxa_fallback"], "p95_ms_llm": s["p95_ms_llm"]})
    return rows
