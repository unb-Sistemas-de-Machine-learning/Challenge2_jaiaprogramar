"""Portão de métricas da CI: os relatórios versionados precisam atingir os mínimos de gates.yaml."""
from __future__ import annotations

import json
from pathlib import Path

from zerodesperdicio import config
from zerodesperdicio.mlops import documentos, frescor
from zerodesperdicio.mlops.gates import GateResult, check_gate, load_gates

_FONTES = {
    "zd-rag-receitas": ("retrieval_eval.json", lambda r: {
        f"{modo}_{nome}": float(r[modo][chave]) for modo in ("hybrid", "pref_hybrid")
        for chave, nome in (("recall@10", "recall_at_10"), ("mrr", "mrr"))}),
    "zd-frescor": ("frescor_eval.json", frescor.metrics_from_report),
    "zd-rag-documentos": ("docs_retrieval_eval.json", documentos.metrics_from_eval),
}


def conferir(pasta: Path | None = None) -> dict[str, GateResult]:
    """Só os mínimos absolutos: a comparação com a produção é feita por `promote`, no registro."""
    pasta = Path(pasta) if pasta else config.reports_dir()
    gates = load_gates()
    saida = {}
    for modelo, (arquivo, extrair) in _FONTES.items():
        try:
            metricas = extrair(json.loads((pasta / arquivo).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as e:
            saida[modelo] = GateResult(False, [f"não consegui ler {arquivo}: {e}"])
            continue
        saida[modelo] = check_gate(gates[modelo], metricas, None, candidate_set="", production_set=None)
    return saida
