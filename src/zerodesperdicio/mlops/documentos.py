"""Ligação do zd-rag-documentos ao registro: a avaliação da base de documentos vira candidata.

Uma versão reúne o que muda a resposta às perguntas: pesos da busca híbrida, nº de trechos, versão
do prompt e modelo do LLM. O portão (mlops/gates.yaml) olha a busca (página certa), o roteador,
as citações e as afirmações de segurança. Voltar atrás = mover a marca `producao` (ADR 0007).
"""
from __future__ import annotations

from zerodesperdicio.mlops import registry

MODEL = "zd-rag-documentos"
_REPORT = "docs_eval.json"


def metrics_from_eval(result: dict) -> dict[str, float]:
    """`page_recall@5` vira `hybrid_page_recall_at_5` (o MLflow não aceita `@`)."""
    out = {f"hybrid_{k.replace('@', '_at_')}": float(v) for k, v in result["hybrid"].items()}
    out["roteador_acuracia"] = float(result["router"]["acuracia"])
    out.update({k: float(v) for k, v in result["answers"]["metrics"].items() if v is not None})
    return out


def eval_set_id(result: dict) -> str:
    return f"{result['eval_set']}+{result['router']['eval_set']}"


def register_candidate(result: dict, params: dict[str, str], chunks_sha256: str, *,
                       model: str = MODEL) -> registry.Version:
    return registry.log_candidate(
        model,
        params=params | {"dados_sha256": chunks_sha256},
        metrics=metrics_from_eval(result),
        artifacts={_REPORT: result},
        eval_set=eval_set_id(result),
        tags={"respostas_por": result["answers"]["origem"]},
    )
