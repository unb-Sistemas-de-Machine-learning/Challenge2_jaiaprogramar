"""Avaliação da busca na base de documentos (ADR 0006).

Conjunto fixo: eval/docs_questions.jsonl, 30 perguntas escritas à mão, cada uma com a(s) página(s)
onde está a resposta (conferidas no PDF). Métrica: a página certa veio entre os k primeiros trechos?

Uso:
    python -m zerodesperdicio.docs_eval            # grava reports/docs_retrieval_eval.json
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .docs_index import MODES, DocsIndex

KS = (1, 3, 5)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected: frozenset[tuple[str, int]]
    answer: str = ""


def load_questions(path: Path | None = None) -> list[Question]:
    path = path or config.docs_eval_path()
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(Question(d["id"], d["question"], frozenset((doc, int(p)) for doc, p in d["expected"]),
                                d.get("answer", "")))
    return out


def eval_set_id(path: Path | None = None) -> str:
    """Identifica o conjunto pelo conteúdo: mudar uma pergunta muda o id (o portão compara só iguais)."""
    data = Path(path or config.docs_eval_path()).read_bytes()
    return f"docs_questions:sha256={hashlib.sha256(data).hexdigest()[:12]}"


def first_hit(hits, expected: frozenset[tuple[str, int]]) -> int | None:
    for pos, h in enumerate(hits, start=1):
        if (h.chunk.doc_id, h.chunk.page) in expected:
            return pos
    return None


def metrics(positions: list[int | None], ks=KS) -> dict[str, float]:
    n = len(positions) or 1
    out = {f"page_recall@{k}": sum(1 for p in positions if p is not None and p <= k) / n for k in ks}
    out["mrr"] = sum(1 / p for p in positions if p is not None) / n
    return {k: round(v, 4) for k, v in out.items()}


def evaluate(index: DocsIndex, questions: list[Question], ks=KS, modes=MODES) -> dict:
    depth = max(ks)
    result: dict = {"n": len(questions), "ks": list(ks), "per_question": []}
    pos_by_mode: dict[str, list[int | None]] = {m: [] for m in modes}
    for q in questions:
        row = {"id": q.id, "question": q.question}
        for m in modes:
            hits = index.search(q.question, depth, m)
            p = first_hit(hits, q.expected)
            pos_by_mode[m].append(p)
            row[m] = {"pos": p, "top": [f"{h.chunk.doc_id}:p{h.chunk.page}" for h in hits]}
        result["per_question"].append(row)
    for m in modes:
        result[m] = metrics(pos_by_mode[m], ks)
    return result


def main() -> None:
    import argparse

    from .docs_index import open_index

    ap = argparse.ArgumentParser(description="Avaliação da busca nos documentos")
    ap.parse_args()
    idx = open_index()
    res = evaluate(idx, load_questions())
    res["eval_set"] = eval_set_id()
    res["corpus_chunks"] = len(idx.chunks)
    res["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = config.reports_dir() / "docs_retrieval_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'modo':<10}" + "".join(f"{k:>16}" for k in res[MODES[0]]))
    for m in MODES:
        print(f"{m:<10}" + "".join(f"{v:>16.2f}" for v in res[m].values()))
    misses = [r["id"] for r in res["per_question"] if r["hybrid"]["pos"] is None]
    print(f"híbrida errou (página certa fora do top {max(KS)}): {misses}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
