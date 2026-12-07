"""Avaliação da base de documentos (ADR 0006): busca, roteador e respostas.

Conjuntos fixos, escritos à mão e versionados no git:
- eval/docs_questions.jsonl: 30 perguntas com a(s) página(s) onde está a resposta (conferidas no PDF).
- eval/router_questions.jsonl: 50 perguntas com a(s) base(s) certa(s) (receitas, documentos ou as duas).

Métricas:
- busca: a página certa veio entre os k primeiros trechos? (page_recall@k, MRR)
- roteador: acurácia (as bases escolhidas são exatamente as do rótulo)
- respostas: citações válidas, página citada correta, afirmações de "está seguro" e, com LLM,
  fidelidade (um LLM juiz confere se cada afirmação está nos trechos citados).

Uso:
    python -m zerodesperdicio.docs_eval              # grava reports/docs_retrieval_eval.json
    python -m zerodesperdicio.docs_eval --registrar  # e registra a candidata zd-rag-documentos no MLflow
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config, docs_answer
from .docs_index import MODES, DocsIndex
from .llm import LLMClient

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


# ---------------------------------------------------------------- roteador

def router_eval_path() -> Path:
    return config.docs_eval_path().parent / "router_questions.jsonl"


def evaluate_router(known_foods: frozenset[str], path: Path | None = None) -> dict:
    from .router import route

    path = path or router_eval_path()
    rows, ok = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            r = route(d["question"], known_foods)
            hit = set(r.bases) == set(d["bases"])
            ok += hit
            rows.append({"id": d["id"], "esperado": sorted(d["bases"]), "obtido": sorted(r.bases), "acertou": hit})
    n = len(rows) or 1
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    return {"n": len(rows), "acuracia": round(ok / n, 4), "eval_set": f"router_questions:sha256={digest}",
            "erros": [r for r in rows if not r["acertou"]]}


# ---------------------------------------------------------------- respostas

JUDGE = """Você confere a fidelidade de uma resposta aos trechos de documentos que ela cita.
Separe a resposta em afirmações (orientações ou fatos). Para cada uma, diga se os trechos fornecidos a sustentam.
Avisos genéricos de cautela ("confira cheiro e aspecto", "na dúvida, descarte") contam como sustentados.
Responda só com JSON, sem texto fora dele: {"afirmacoes": <total>, "sustentadas": <quantas os trechos sustentam>}"""


def judge_faithfulness(llm: LLMClient, answer_text: str, hits) -> float | None:
    """Fração das afirmações sustentadas pelos trechos (LLM como juiz). None se o juiz falhar."""
    ctx = "\n\n".join(f"[D{i}] ({h.citation})\n{h.chunk.text}" for i, h in enumerate(hits, start=1))
    try:
        raw = llm.complete(JUDGE, f"Trechos:\n{ctx}\n\nResposta:\n{answer_text}")
        m = re.search(r"\{.*\}", raw, re.S)
        d = json.loads(m.group(0)) if m else {}
        total, ok = int(d["afirmacoes"]), int(d["sustentadas"])
    except Exception:  # noqa: BLE001 - juiz falhou: a pergunta fica fora da média
        return None
    return 1.0 if total <= 0 else max(0.0, min(1.0, ok / total))


def evaluate_answers(index: DocsIndex, questions: list[Question], llm: LLMClient | None, k: int = 4,
                     judge: LLMClient | None = None) -> dict:
    rows, faith = [], []
    for q in questions:
        hits = index.search(q.question, k)
        ans = docs_answer.answer(q.question, hits, [], llm)
        pages = [(h.chunk.doc_id, h.chunk.page) for h in ans.cited]
        row = {"id": q.id, "origem": ans.source, "motivo": ans.reason,
               "citacao_valida": ans.reason not in ("sem_citacao", "citacao_inexistente"),
               "pagina_correta": any(p in q.expected for p in pages),
               "citou": [f"{d}:p{p}" for d, p in pages], "afirmacoes_seguro": docs_answer.safe_claims(ans.text),
               "resposta": ans.text}
        if judge is not None and ans.source == "llm":
            row["fidelidade"] = judge_faithfulness(judge, ans.text, list(ans.cited) or hits)
            if row["fidelidade"] is not None:
                faith.append(row["fidelidade"])
        rows.append(row)
    n = len(rows) or 1
    metrics = {
        "citacoes_validas": round(sum(r["citacao_valida"] for r in rows) / n, 4),
        "pagina_citada_correta": round(sum(r["pagina_correta"] for r in rows) / n, 4),
        "afirmacoes_seguro": float(sum(r["afirmacoes_seguro"] for r in rows)),
        "taxa_llm": round(sum(r["origem"] == "llm" for r in rows) / n, 4),
        "fidelidade": round(sum(faith) / len(faith), 4) if faith else None,
    }
    origem = f"llm:{llm.name}" if llm is not None else "regras"
    return {"k": k, "origem": origem, "prompt_versao": docs_answer.PROMPT_VERSION,
            "prompt_hash": docs_answer.prompt_hash(), "metrics": metrics, "per_question": rows}


def _known_foods() -> frozenset[str]:
    """Alimentos que o roteador reconhece: os ingredientes da base de receitas, se ela existir."""
    from .ingredient_rules import STAPLES
    from .recipes import load_recipes

    rp = config.recipes_path()
    if not rp.exists():
        return frozenset()
    return frozenset(k for r in load_recipes(rp) for k in r.ingredient_keys) - STAPLES


def main() -> None:
    import argparse

    from .docs_index import WEIGHTS, open_index
    from .docs_pipeline import sha256
    from .llm import get_llm

    ap = argparse.ArgumentParser(description="Avaliação da base de documentos: busca, roteador e respostas")
    ap.add_argument("--registrar", action="store_true", help="registra a candidata zd-rag-documentos no MLflow")
    ap.add_argument("--sem-llm", action="store_true", help="respostas só por regras, mesmo com chave da API")
    ap.add_argument("-k", type=int, default=4, help="trechos entregues à resposta")
    args = ap.parse_args()
    idx = open_index()
    res = evaluate(idx, load_questions())
    res["eval_set"] = eval_set_id()
    res["corpus_chunks"] = len(idx.chunks)
    res["router"] = evaluate_router(_known_foods())
    llm = None if args.sem_llm else get_llm()
    res["answers"] = evaluate_answers(idx, load_questions(), llm, args.k, judge=llm)
    res["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = config.reports_dir() / "docs_retrieval_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'modo':<10}" + "".join(f"{k:>16}" for k in res[MODES[0]]))
    for m in MODES:
        print(f"{m:<10}" + "".join(f"{v:>16.2f}" for v in res[m].values()))
    misses = [r["id"] for r in res["per_question"] if r["hybrid"]["pos"] is None]
    print(f"híbrida errou (página certa fora do top {max(KS)}): {misses}")
    r = res["router"]
    print(f"roteador: acurácia {r['acuracia']:.2f} em {r['n']} perguntas; erros: {[e['id'] for e in r['erros']]}")
    a = res["answers"]
    print(f"respostas ({a['origem']}): " + ", ".join(
        f"{k}={'—' if v is None else round(v, 3)}" for k, v in a["metrics"].items()))
    print(f"-> {out}")
    if args.registrar:
        from .mlops import documentos

        params = {"pesos": json.dumps(WEIGHTS), "k_trechos": str(args.k), "prompt_versao": a["prompt_versao"],
                  "prompt_hash": a["prompt_hash"], "respostas_por": a["origem"],
                  "embedding_model": idx.embedder.name}
        v = documentos.register_candidate(res, params, sha256(config.docs_chunks_path()))
        print(f"{v.model}: candidata v{v.version} registrada")
        print(f"Para colocar em produção: make promote MODEL={v.model} VERSION={v.version}")


if __name__ == "__main__":
    main()
