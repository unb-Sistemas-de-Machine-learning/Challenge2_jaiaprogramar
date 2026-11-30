"""Busca na base de documentos (Guia Alimentar e cartilhas): embeddings + BM25, fundidos por RRF.

Embeddings sozinhos se perdem com nomes de alimentos ("chuchu", "jiló"); BM25 sozinho não entende
paráfrases ("ficando mole" ~ "perde a firmeza"). A fusão por posição (RRF) combina os dois sem
precisar calibrar escalas de pontuação.

Uso:
    python -m zerodesperdicio.docs_index build
    python -m zerodesperdicio.docs_index search "o tomate está ficando mole, o que faço?"
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .docs_pipeline import Chunk, citation, load_chunks
from .index import Embedder

COLLECTION = "docs"
MANIFEST = "docs_index_manifest.json"
RRF_K = 60
# Pesos da fusão. Medido no conjunto de 30 perguntas: os embeddings sozinhos acertam pouco
# (nomes de alimentos), então a busca por palavras pesa mais. Ver reports/docs_retrieval_eval.json.
WEIGHTS = {"semantic": 0.5, "lexical": 1.0, "heading": 1.0}
MODES = ("semantic", "lexical", "hybrid")

_STOP = frozenset("""
a o as os um uma uns umas de do da dos das no na nos nas em ao aos à às por pelo pela pelos pelas para pra
com sem e ou que se é são ser foi era há mais menos muito muita muitos muitas como quando onde qual quais
seu sua seus suas meu minha eu você voce ele ela eles elas isso isto esse essa este esta ja já não nao sim
tem têm ter está esta estão estao estou fazer faço faco posso pode podem deve devem também tambem
""".split())


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", _fold(text)):
        if len(w) < 3 or w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s"):  # plural simples: tomates -> tomate, folhas -> folha
            w = w[:-1]
        out.append(w)
    return out


# O usuário fala "guardar", "dura quanto tempo"; as cartilhas dizem "armazenar", "conservar".
# Expansão só na consulta, só na busca por palavras.
SYNONYMS = {
    "guardar": ("armazenar", "conservar"), "guardo": ("armazenar", "conservar"),
    "guarda": ("armazenar", "conservar"), "dura": ("conservar", "armazenar"),
    "duram": ("conservar", "armazenar"), "aguenta": ("conservar", "armazenar"),
    "estragar": ("estragada", "conservar"), "estragado": ("estragada",), "estragou": ("estragada",),
    "mole": ("textura", "amolecida"), "murcha": ("murchar", "murchando"), "murchando": ("murchar",),
    "mofo": ("mofada",), "mofado": ("mofada",), "lavar": ("higienizar", "sanitizacao"),
    "limpar": ("higienizar",), "sobra": ("preparacoe", "refrigeracao"), "sobrou": ("preparacoe", "refrigeracao"),
    "aproveitar": ("aproveitamento",), "jogar": ("desperdicio", "aproveitamento"),
    "geladeira": ("refrigeracao",), "congelar": ("congelado", "congelamento"),
}


def expand(tokens: list[str]) -> list[str]:
    return tokens + [s for t in tokens for s in SYNONYMS.get(t, ())]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    @property
    def citation(self) -> str:
        return citation(self.chunk)


def rrf(rankings: list[list[str]], k: int = RRF_K, weights: list[float] | None = None) -> list[tuple[str, float]]:
    acc: dict[str, float] = {}
    weights = weights or [1.0] * len(rankings)
    for ranking, w in zip(rankings, weights):
        for pos, cid in enumerate(ranking, start=1):
            acc[cid] = acc.get(cid, 0.0) + w / (k + pos)
    return sorted(acc.items(), key=lambda x: -x[1])


class DocsIndex:
    def __init__(self, path: Path, embedder: Embedder, chunks: list[Chunk] | None = None,
                 include_recipes: bool = False, weights: dict[str, float] | None = None):
        import chromadb
        from chromadb.config import Settings

        self.path = Path(path)
        self.embedder = embedder
        self.include_recipes = include_recipes
        self.weights = weights or WEIGHTS
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.path), settings=Settings(anonymized_telemetry=False))
        self.chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._bm25: BM25 | None = None
        if chunks is not None:
            self._set_chunks(chunks)

    def _keep(self, chunks: list[Chunk]) -> list[Chunk]:
        return chunks if self.include_recipes else [c for c in chunks if c.kind != "receita"]

    def _set_chunks(self, chunks: list[Chunk]) -> None:
        chunks = self._keep(chunks)
        self.chunks = chunks
        self._heading_tokens = [set(tokenize(c.heading)) for c in chunks]
        self._by_id = {c.id: c for c in chunks}
        self._bm25 = BM25([tokenize(c.embedding_text()) for c in chunks])

    def _collection(self):
        try:
            return self._client.get_collection(COLLECTION, embedding_function=None)
        except Exception:
            return None

    def build(self, chunks: list[Chunk], chunks_sha256: str) -> dict:
        if self._collection() is not None:
            self._client.delete_collection(COLLECTION)
        col = self._client.create_collection(COLLECTION, embedding_function=None,
                                             configuration={"hnsw": {"space": "cosine"}})
        chunks = self._keep(chunks)
        texts = [c.embedding_text() for c in chunks]
        vecs = self.embedder.embed(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        for i in range(0, len(chunks), 2000):
            part = chunks[i:i + 2000]
            col.add(ids=[c.id for c in part], embeddings=vecs[i:i + 2000], documents=texts[i:i + 2000],
                    metadatas=[{"doc_id": c.doc_id, "page": c.page} for c in part])
        self._set_chunks(chunks)
        manifest = {
            "model": self.embedder.name,
            "dim": int(vecs.shape[1]) if len(vecs) else 0,
            "count": col.count(),
            "chunks_sha256": chunks_sha256,
            "include_recipes": self.include_recipes,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (self.path / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def count(self) -> int:
        col = self._collection()
        return col.count() if col is not None else 0

    def semantic(self, query: str, k: int) -> list[tuple[str, float]]:
        col = self._collection()
        if col is None or col.count() == 0:
            return []
        q = self.embedder.embed([query])[0]
        res = col.query(query_embeddings=[q], n_results=min(k, col.count()), include=["distances"])
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def lexical(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._bm25:
            return []
        s = self._bm25.scores(expand(tokenize(query)))
        top = np.argsort(-s)[:k]
        return [(self.chunks[i].id, float(s[i])) for i in top if s[i] > 0]

    def by_heading(self, query: str, k: int) -> list[tuple[str, float]]:
        """Trechos cujo título (o alimento, nas cartilhas) aparece na pergunta.

        Basta uma palavra do título: "Abóbora/Moranga" casa com "abri uma abóbora".
        Pontuação = fração do título presente na pergunta.
        """
        q = set(tokenize(query))
        hits = [(c.id, len(h & q) / len(h)) for c, h in zip(self.chunks, self._heading_tokens) if h & q]
        return sorted(hits, key=lambda x: -x[1])[:k]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", depth: int = 50) -> list[Hit]:
        if mode == "semantic":
            ranked = self.semantic(query, k)
        elif mode == "lexical":
            ranked = self.lexical(query, k)
        elif mode == "hybrid":
            w = self.weights
            lex = self.lexical(query, depth)
            lex_rank = {cid: i for i, (cid, _) in enumerate(lex)}
            # entre trechos do mesmo alimento, vale a ordem da busca por palavras (ex.: "COMO ARMAZENAR")
            head = sorted(self.by_heading(query, depth), key=lambda x: (-x[1], lex_rank.get(x[0], depth)))
            ranked = rrf([[c for c, _ in self.semantic(query, depth)], [c for c, _ in lex], [c for c, _ in head]],
                         weights=[w["semantic"], w["lexical"], w["heading"]])[:k]
        else:
            raise ValueError(f"modo desconhecido: {mode}")
        return [Hit(self._by_id[cid], s) for cid, s in ranked if cid in self._by_id]


def open_index(embedder: Embedder | None = None) -> DocsIndex:
    """Índice de produção (pasta data/index_docs) com os trechos de data/processed."""
    from .index import FastEmbedder, read_manifest

    if not config.docs_chunks_path().exists():
        raise FileNotFoundError("Base de documentos ausente. Rode: make docs-fetch docs-build docs-index")
    embedder = embedder or FastEmbedder()
    idx = DocsIndex(config.docs_index_dir(), embedder, load_chunks())
    m = read_manifest_docs(config.docs_index_dir())
    if m is None or idx.count() == 0:
        raise FileNotFoundError("Índice de documentos ausente. Rode: make docs-index")
    if m["model"] != embedder.name:
        raise ValueError(f"Índice gerado com {m['model']}, mas o embedder atual é {embedder.name}. Rode: make docs-index")
    return idx


def read_manifest_docs(path: Path) -> dict | None:
    p = Path(path) / MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    import argparse

    from .docs_pipeline import sha256
    from .index import FastEmbedder

    ap = argparse.ArgumentParser(description="Índice da base de documentos")
    ap.add_argument("step", choices=["build", "search"])
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    args = ap.parse_args()
    if args.step == "build":
        idx = DocsIndex(config.docs_index_dir(), FastEmbedder())
        m = idx.build(load_chunks(), sha256(config.docs_chunks_path()))
        print(json.dumps(m, indent=2))
    else:
        if not args.query:
            ap.error("informe a pergunta")
        for h in open_index().search(args.query, args.k, args.mode):
            print(f"[{h.citation}] {h.chunk.heading or ''} — {h.chunk.text[:200]}")


if __name__ == "__main__":
    main()
