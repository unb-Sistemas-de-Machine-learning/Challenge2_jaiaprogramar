"""Base 2 do RAG: Guia Alimentar e cartilhas do Ministério da Saúde (ADR 0006).

PDF -> texto por página (com o número IMPRESSO da página, que é o que se cita)
    -> limpeza (cabeçalhos/rodapés repetidos, números de página, hifenização)
    -> trechos que nunca atravessam páginas (a citação "doc, p. N" fica exata)
    -> manifesto com fonte, licença, URL, data e hash de cada PDF.

Uso:
    python -m zerodesperdicio.docs_pipeline fetch   # baixa os PDFs para data/raw/docs
    python -m zerodesperdicio.docs_pipeline build   # gera docs_pages.jsonl, docs_chunks.jsonl e docs_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config

LICENSE = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/deed.pt"
CHUNK_CHARS = 900
MIN_PAGE_CHARS = 80
MIN_CHUNK_CHARS = 80
# Páginas de receita: receitas são a Base 1 (Wikilivros). A Base 2 serve para orientar
# (conservar, escolher, aproveitar), então essas páginas são marcadas e ficam fora do índice.
RECIPE_PAGE = re.compile(r"(?i)modo de (preparo|fazer)|INFORMAÇÃO NUTRICIONAL|Rendimento:|TIPO DE PREPARAÇÃO")  # menos que isso costuma ser legenda de imagem ("SALSA MILHO TA RO")


@dataclass(frozen=True)
class DocSource:
    doc_id: str
    title: str
    short: str  # nome curto usado na citação
    file: str
    url: str
    # página impressa = página do PDF (1, 2, ...) + page_offset. Conferido à mão no sumário de cada obra.
    page_offset: int
    year: int
    license: str = LICENSE


SOURCES: tuple[DocSource, ...] = (
    DocSource("guia_alimentar", "Guia alimentar para a população brasileira (2ª ed.)", "Guia Alimentar",
              "guia_alimentar_2ed.pdf",
              "https://bvsms.saude.gov.br/bvs/publicacoes/guia_alimentar_populacao_brasileira_2ed.pdf",
              page_offset=-1, year=2014),
    DocSource("cozinha_flv", "Na cozinha com as frutas, legumes e verduras", "Na Cozinha com FLV",
              "cozinha_flv.pdf",
              "https://bvsms.saude.gov.br/bvs/publicacoes/cozinha_frutas_legumes_verduras.pdf",
              page_offset=0, year=2016),
    DocSource("alimentos_regionais", "Alimentos regionais brasileiros (2ª ed.)", "Alimentos Regionais",
              "alimentos_regionais_2ed.pdf",
              "https://bvsms.saude.gov.br/bvs/publicacoes/alimentos_regionais_brasileiros_2ed.pdf",
              page_offset=-1, year=2015),
)
SOURCES_BY_ID = {s.doc_id: s for s in SOURCES}


@dataclass(frozen=True)
class Page:
    doc_id: str
    page: int  # número impresso
    pdf_page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    page: int
    heading: str
    text: str
    kind: str = "orientacao"  # ou "receita"

    def embedding_text(self) -> str:
        # o título já abre o texto da seção; repetir ajuda os trechos 2, 3... da mesma seção
        return self.text if not self.heading or self.text.startswith(self.heading) \
            else f"{self.heading}. {self.text}"


# ---------------------------------------------------------------- limpeza

_DIGITS_ONLY = re.compile(r"^\s*\d{1,6}\s*$")  # o Guia imprime pares como "127126"
_LIGATURE = re.compile(r"/([a-z])_([a-z])")  # pypdf devolve a ligadura "fi" como "/f_i"
EDGE_LINES = 3  # cabeçalho/rodapé: só as primeiras e últimas linhas de cada página


def _line_key(line: str) -> str:
    """Linha sem números e espaços: 'as frutas, legumes e verduras 21' e '... 23' viram a mesma chave."""
    return re.sub(r"[\d\s]+", " ", line).strip().lower()


def _edges(lines: list[str]) -> list[str]:
    return lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def boilerplate_lines(raw_pages: list[str], min_share: float = 0.08, min_count: int = 4) -> set[str]:
    """Chaves de linhas curtas que se repetem no topo ou no rodapé de muitas páginas."""
    counts: Counter[str] = Counter()
    for text in raw_pages:
        lines = [l for l in text.splitlines() if l.strip()]
        counts.update({_line_key(l) for l in _edges(lines) if len(l.strip()) <= 80})
    limit = max(min_count, int(min_share * len(raw_pages)))
    return {k for k, c in counts.items() if k and c >= limit}


def clean_page(text: str, boilerplate: set[str]) -> str:
    text = _LIGATURE.sub(r"\1\2", text)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    n = len(lines)
    kept = []
    for i, s in enumerate(lines):
        at_edge = i < EDGE_LINES or i >= n - EDGE_LINES
        # um rótulo logo depois de um título é início de seção ('Abacate' / 'CARACTERÍSTICAS ...'), não cabeçalho
        opens_section = bool(kept) and _is_label(s) and _is_title(kept[-1])
        if _DIGITS_ONLY.match(s) or (at_edge and not opens_section and _line_key(s) in boilerplate):
            continue
        kept.append(s)
    out = "\n".join(kept)
    out = re.sub(r"(?<=[a-záéíóúâêôãõç])-\n(?=[a-záéíóúâêôãõç])", "", out)  # hifenização de fim de linha
    return out


def flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_label(line: str) -> bool:
    """Rótulo em caixa alta, como 'CARACTERÍSTICAS NUTRICIONAIS' ou 'COMO ARMAZENAR'."""
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 6 and all(c.isupper() for c in letters)


def _is_title(line: str) -> bool:
    return (2 <= len(line) <= 40 and line[0].isupper() and not _is_label(line)
            and not line.rstrip().endswith((".", ",", ";", ":")) and len(line.split()) <= 5)


def sections(text: str) -> list[tuple[str, str]]:
    """Separa a página em seções (título, texto).

    Nas cartilhas cada alimento abre com o nome seguido de um rótulo em caixa alta
    ('Abacate' / 'CARACTERÍSTICAS NUTRICIONAIS'). Em páginas de duas colunas o PDF entrega os
    dois nomes juntos no topo ('Beterraba' / 'Cenoura' / 'CARACTERÍSTICAS ...'): esses nomes são
    distribuídos, em ordem, entre as seções que abrem com o mesmo rótulo.
    Sem esse padrão, a página é uma seção só.
    """
    lines = text.splitlines()
    first = next((i for i in range(1, len(lines)) if _is_label(lines[i]) and _is_title(lines[i - 1])), None)
    if first is None:
        return [("", text)]
    opens = [i for i in range(first, len(lines)) if lines[i] == lines[first]]
    lead_start = first
    while lead_start > 0 and _is_title(lines[lead_start - 1]):
        lead_start -= 1
    queue = lines[lead_start:first]
    out = []
    if lead_start > 0:
        out.append(("", "\n".join(lines[:lead_start])))
    starts = [lead_start] + [a - 1 if _is_title(lines[a - 1]) else a for a in opens[1:]]
    for k, (a, b) in enumerate(zip(starts, starts[1:] + [len(lines)])):
        own = k > 0 and _is_title(lines[a])
        title = lines[a] if own else (queue.pop(0) if queue else "")
        out.append((title, "\n".join(lines[a:b])))
    return out


# ---------------------------------------------------------------- trechos

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


def split_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Pedaços de até `size` caracteres, cortando em fim de frase.

    A última frase (se curta) se repete no começo do próximo pedaço, para não perder contexto.
    """
    pieces: list[str] = []
    cur: list[str] = []
    for s in (x for x in _SENTENCE_END.split(flatten(text)) if x):
        while len(s) > size:  # frase enorme (tabela, lista sem pontuação): corta no espaço
            cut = s.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces.append(s[:cut].strip())
            s = s[cut:].strip()
        if cur and len(" ".join(cur)) + 1 + len(s) > size:
            pieces.append(" ".join(cur))
            cur = [cur[-1]] if len(cur[-1]) < size // 3 else []
        cur.append(s)
    if cur:
        pieces.append(" ".join(cur))
    return [p for i, p in enumerate(pieces) if p and not (i and pieces[i - 1].endswith(p))]


def chunk_page(page: Page, size: int = CHUNK_CHARS) -> list[Chunk]:
    """Trechos de uma página. Nunca atravessam páginas, então a citação 'doc, p. N' é exata."""
    if len(flatten(page.text)) < MIN_PAGE_CHARS:
        return []
    kind = "receita" if RECIPE_PAGE.search(page.text) else "orientacao"
    out: list[Chunk] = []
    for heading, body in sections(page.text):
        for piece in split_text(body, size):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            out.append(Chunk(f"{page.doc_id}:p{page.page}:c{len(out)}", page.doc_id, page.page, heading, piece, kind))
    return out


# ---------------------------------------------------------------- PDF

def extract_pages(pdf_path: Path, source: DocSource) -> list[Page]:
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # avisos de fonte não afetam o texto
    reader = PdfReader(str(pdf_path))
    raw = [p.extract_text() or "" for p in reader.pages]
    bp = boilerplate_lines(raw)
    pages = []
    for i, text in enumerate(raw, start=1):
        printed = i + source.page_offset
        if printed < 1:
            continue
        pages.append(Page(source.doc_id, printed, i, clean_page(text, bp)))
    return pages


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(sources=SOURCES) -> None:
    out = config.docs_raw_dir()
    out.mkdir(parents=True, exist_ok=True)
    for s in sources:
        dest = out / s.file
        if dest.exists() and dest.stat().st_size > 0:
            print(f"ok (já existe): {dest}")
            continue
        print(f"baixando {s.url}")
        tmp = dest.with_suffix(".part")
        req = urllib.request.Request(s.url, headers={"User-Agent": "zerodesperdicio-academic/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        if not tmp.read_bytes()[:5] == b"%PDF-":
            tmp.unlink()
            raise RuntimeError(f"{s.url} não devolveu um PDF")
        tmp.rename(dest)
        # Persist the actual download time separately: file mtimes are not portable through DVC/copies.
        downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        metadata = dest.with_suffix(dest.suffix + ".json")
        metadata.write_text(json.dumps({"downloaded_at": downloaded_at}, indent=2), encoding="utf-8")


def _downloaded_at(pdf: Path) -> str:
    """Retorna somente a data registrada pelo fetch; nunca infere pelo mtime local."""
    metadata_path = pdf.with_suffix(pdf.suffix + ".json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return metadata.get("downloaded_at") or "desconhecida"
    except (OSError, json.JSONDecodeError):
        return "desconhecida"


def build(sources=SOURCES) -> dict:
    raw_dir = config.docs_raw_dir()
    missing = [s.file for s in sources if not (raw_dir / s.file).exists()]
    if missing:
        raise SystemExit(f"PDFs ausentes em {raw_dir}: {missing}. Rode: make docs-fetch")
    all_pages: list[Page] = []
    all_chunks: list[Chunk] = []
    docs = []
    for s in sources:
        pdf = raw_dir / s.file
        pages = extract_pages(pdf, s)
        chunks = [c for p in pages for c in chunk_page(p)]
        all_pages += pages
        all_chunks += chunks
        docs.append(asdict(s) | {
            "license_url": LICENSE_URL,
            "pdf_sha256": sha256(pdf),
            # Só é conhecida quando registrada no momento do fetch; mtimes não são portáveis.
            "downloaded_at": _downloaded_at(pdf),
            "pdf_pages": len(pages) - min(0, s.page_offset) if pages else 0,
            "pages_with_text": sum(1 for p in pages if len(flatten(p.text)) >= MIN_PAGE_CHARS),
            "chunks": len(chunks),
            "chunks_receita": sum(1 for c in chunks if c.kind == "receita"),
        })
    config.docs_pages_path().parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(config.docs_pages_path(), [asdict(p) for p in all_pages])
    _write_jsonl(config.docs_chunks_path(), [asdict(c) for c in all_chunks])
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_chars": CHUNK_CHARS,
        "documents": docs,
        "pages": len(all_pages),
        "chunks": len(all_chunks),
        "chunks_sha256": sha256(config.docs_chunks_path()),
    }
    config.docs_manifest_path().write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_chunks(path: Path | None = None) -> list[Chunk]:
    path = path or config.docs_chunks_path()
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def citation(chunk: Chunk) -> str:
    return f"{SOURCES_BY_ID[chunk.doc_id].short}, p. {chunk.page}" if chunk.doc_id in SOURCES_BY_ID \
        else f"{chunk.doc_id}, p. {chunk.page}"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Base de documentos do ZeroDesperdício")
    ap.add_argument("step", choices=["fetch", "build"])
    args = ap.parse_args()
    if args.step == "fetch":
        fetch()
    else:
        m = build()
        print(json.dumps({k: v for k, v in m.items() if k != "documents"}, indent=2))
        for d in m["documents"]:
            print(f"  {d['doc_id']}: {d['pages_with_text']} páginas com texto, {d['chunks']} trechos")


if __name__ == "__main__":
    main()