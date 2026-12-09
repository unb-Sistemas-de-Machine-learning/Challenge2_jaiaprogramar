"""Apoio ao app Streamlit: orquestrador com a configuração da versão `producao` do registro."""
from __future__ import annotations

import re

import json

from zerodesperdicio import config
from zerodesperdicio.agents import Orchestrator, check_data_ready, load_orchestrator
from zerodesperdicio.mlops import registry
from zerodesperdicio.mlops.rag import MODEL, ProductionInfo, production_config, production_eval


RESTART_NOTE = "Promoções e voltas atrás valem após reiniciar o app."
_EVAL_MODES = ("semantic", "lexical", "hybrid")
_EVAL_METRICS = ("recall@1", "recall@5", "recall@10", "mrr")


def production_message(info: ProductionInfo) -> tuple[str, str]:
    """Tipo ("success" ou "warning") e texto para a aba "Dados e métricas"."""
    if info.version is not None and info.warning:
        return "warning", f"Recuperação: {MODEL} v{info.version} (marca producao). {info.warning}"
    if info.version is not None:
        return "success", f"Recuperação: {MODEL} v{info.version} (marca producao)."
    return "warning", info.warning or "Usando a configuração padrão do código."


def build_orchestrator() -> tuple[Orchestrator, ProductionInfo]:
    """Confere os dados antes de consultar o registro; sem dados, `DataNotReady` e nada de MLflow."""
    manifest = check_data_ready()  # lança DataNotReady antes de qualquer acesso ao registro
    rag, info = production_config(manifest.get("model"), recipes_sha256=manifest.get("recipes_sha256"))
    return load_orchestrator(rag, manifest=manifest), info


def _valid_eval(ev: object) -> bool:
    return (isinstance(ev, dict)
            and all(isinstance(ev.get(m), dict) and all(k in ev[m] for k in _EVAL_METRICS) for m in _EVAL_MODES)
            and all(k in ev for k in ("n", "seed", "keep")))


def _local_eval() -> dict | None:
    rep = config.reports_dir() / "retrieval_eval.json"
    try:
        ev = json.loads(rep.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ev if _valid_eval(ev) else None


def panel_eval(info: ProductionInfo, *, model: str = MODEL) -> tuple[dict | None, str]:
    """Avaliação para o painel "Qualidade da recuperação" e uma legenda que diz de onde ela veio.

    Com versão em produção, mostra a avaliação registrada com ela, e não a última rodada local,
    que pode ser de uma candidata recusada. Sem produção, ou se o registro falhar, usa a última
    avaliação local e avisa.
    """
    if info.version is not None:
        try:
            ev = production_eval(info.version, model=model)
            if _valid_eval(ev):
                return ev, f"Avaliação registrada com a versão em produção ({model} v{info.version})."
            problem = "avaliação registrada em formato inesperado"
        except Exception as e:  # noqa: BLE001 - o painel nunca derruba o app
            problem = str(e)
        note = (f"Não foi possível ler a avaliação da v{info.version} no registro ({problem}); mostrando a "
                "última avaliação local, que pode ser de outra versão.")
    else:
        note = "Nenhuma versão em produção: mostrando a última avaliação local (make eval)."
    return _local_eval(), note


def registry_overview(models: dict[str, list[str]]) -> list[dict]:
    """Uma linha por modelo: versão em produção, métricas do portão e data. Nunca lança."""
    rows = []
    for model, metric_names in models.items():
        try:
            v = registry.production(model)
        except Exception as e:  # noqa: BLE001 - o monitoramento nunca derruba o app
            rows.append({"modelo": model, "producao": "indisponível", "metricas": str(e), "desde": ""})
            continue
        if v is None:
            rows.append({"modelo": model, "producao": "nenhuma", "metricas": "", "desde": ""})
            continue
        metrics = ", ".join(f"{n}={v.metrics[n]:.3f}" for n in metric_names if n in v.metrics)
        since = (v.tags.get("retorno_em") or v.tags.get("promovida_em") or "")[:16].replace("T", " ")
        rows.append({"modelo": model, "producao": f"v{v.version}", "metricas": metrics, "desde": since})
    return rows


_MARCADOR = re.compile(r"[ \t]*\[([DR])(\d+)\]")


def sem_marcadores(texto: str, trechos=()) -> str:
    """Tira os marcadores [D1]/[R1] do texto mostrado à pessoa. Um [D#] sem a fonte escrita logo
    depois vira "(documento, p. N)", para a página citada não se perder."""
    def troca(m):
        n = int(m.group(2))
        if m.group(1) == "D" and 1 <= n <= len(trechos):
            fonte = f"({trechos[n - 1].citation})"
            if not m.string[m.end():].lstrip().startswith(fonte):
                return f" {fonte}"
        return ""

    return _MARCADOR.sub(troca, texto)
