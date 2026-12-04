#!/usr/bin/env python3
"""Validate and normalize AgriFreshNET or another freshness image dataset.

Expected input layout (label directory may be nested under product):
    INPUT/<product>/<fresh-or-semi-fresh-or-rotten>/<image>
    INPUT/<fresh-or-semi-fresh-or-rotten>/<product>/<image>
    INPUT/<fresh-or-semi-fresh-or-rotten>_<product>/<image>
    INPUT/<fresh-or-semi-fresh-or-rotten>/<image>

Files are copied, never moved or deleted from the source. Corrupt and duplicate
images are omitted from the output and recorded in the manifest, with their path
relative to --input-dir in the `source_path` column. A duplicate whose label or
product differs from the first occurrence is flagged as a conflict in `notes`.

The manifest is written while the run progresses, so an interruption leaves a
manifest that matches the files already copied. The output directory must be
empty; pass --clean to discard a previous run (only the folders and manifest
created by this script are removed).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
from pathlib import Path
from typing import Iterable

VALID_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# .jfif is a JPEG; it is stored as .jpg so common tools recognize it.
OUTPUT_EXTENSION = {".jfif": ".jpg"}
MANIFEST_COLUMNS = ["image_path", "source_path", "label", "source", "product", "status", "sha256", "notes"]
OUTPUT_LABEL_DIRS = ("produto_fresco", "produto_estragado")
LABEL_ALIASES = {
    "produto_fresco": "produto_fresco", "fresh": "produto_fresco", "ripe": "produto_fresco",
    "fresco": "produto_fresco", "fresh_fruits": "produto_fresco", "fresh_vegetables": "produto_fresco",
    "produto_estragado": "produto_estragado", "spoiled": "produto_estragado", "rotten": "produto_estragado",
    "estragado": "produto_estragado", "rotten_fruits": "produto_estragado", "rotten_vegetables": "produto_estragado",
}

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    print("Dependência ausente: instale Pillow com `python -m pip install Pillow`.", file=sys.stderr)
    raise SystemExit(2)


def slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_").lower()
    return value or "produto_nao_informado"


def image_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            yield path


def identify(path: Path, root: Path) -> tuple[str, str] | None:
    parts = path.relative_to(root).parts[:-1]
    for index in range(len(parts) - 1, -1, -1):
        component = parts[index].lower().replace("-", "_").replace(" ", "_")
        candidate = LABEL_ALIASES.get(component)
        if candidate:
            if index > 0:
                product = parts[index - 1]
            elif len(parts) > 1:
                product = parts[1]  # INPUT/<label>/<product>/<image>
            else:
                product = "produto_nao_informado"
            return candidate, slug(product)

        tokens = [token for token in component.split("_") if token]
        stage_tokens = {"fresh", "fresco", "ripe", "semi", "semifresh", "rotten", "spoiled", "estragado"}
        has_semi = "semi" in tokens or "semifresh" in tokens
        has_fresh = "fresh" in tokens or "fresco" in tokens or "ripe" in tokens
        has_spoiled = "rotten" in tokens or "spoiled" in tokens or "estragado" in tokens
        if has_fresh or has_semi or has_spoiled:
            label = "produto_fresco" if has_fresh and not has_semi and not has_spoiled else "produto_estragado"
            product_tokens = [token for token in tokens if token not in stage_tokens]
            if product_tokens:
                product = "_".join(product_tokens)
            elif index > 0:
                product = parts[index - 1]
            elif len(parts) > 1:
                product = parts[1]
            else:
                product = "produto_nao_informado"
            return label, slug(product)
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_output(output_root: Path, manifest_path: Path, clean: bool) -> str | None:
    """Return an error message if the output directory cannot be used, else prepare it."""
    if output_root.exists() and not output_root.is_dir():
        return f"A saída existe e não é um diretório: {output_root}"
    existing = sorted(output_root.iterdir()) if output_root.exists() else []
    if existing and not clean:
        return (f"A pasta de saída não está vazia: {output_root}. Use uma pasta vazia ou --clean "
                "para descartar a execução anterior.")
    if existing:
        owned = set(OUTPUT_LABEL_DIRS) | {manifest_path.name}
        unknown = [item.name for item in existing if item.name not in owned]
        if unknown:
            return ("--clean só remove o que este script cria (produto_fresco, produto_estragado e o manifesto). "
                    f"Há outros itens em {output_root}: {', '.join(unknown[:5])}")
        for item in existing:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    output_root.mkdir(parents=True, exist_ok=True)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True, help="Diretório original, organizado por produto/rótulo ou rótulo")
    parser.add_argument("--output-dir", type=Path, required=True, help="Diretório organizado de saída (deve estar vazio)")
    parser.add_argument("--source", required=True, help="Identificador curto da fonte, ex.: kaggle_fvd_2026 ou fotos_equipe")
    parser.add_argument("--manifest", type=Path, help="CSV de saída; padrão: <output-dir>/manifest.csv")
    parser.add_argument("--clean", action="store_true",
                        help="Descarta a execução anterior na pasta de saída (remove só o que este script gera)")
    args = parser.parse_args(argv)

    source_root = args.input_dir.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve() if args.manifest else output_root / "manifest.csv"
    if not source_root.is_dir():
        parser.error(f"Diretório de entrada não existe: {source_root}")
    if source_root == output_root or source_root in output_root.parents:
        parser.error("A saída não pode ser o próprio diretório de entrada nem estar dentro dele.")
    if output_root in source_root.parents:
        parser.error("A entrada não pode estar dentro do diretório de saída.")
    problem = prepare_output(output_root, manifest_path, args.clean)
    if problem:
        parser.error(problem)

    # first occurrence of each content hash: (label, product, source_path)
    seen: dict[str, tuple[str, str, str]] = {}
    counts = {"copied": 0, "corrupt": 0, "duplicate": 0, "conflict": 0, "unlabeled": 0, "unsupported": 0}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()

        def record(**row: str) -> None:
            writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})
            stream.flush()  # manifest stays consistent with what was already copied

        for path in sorted(source_root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in VALID_EXTENSIONS:
                counts["unsupported"] += 1
                continue
            classification = identify(path, source_root)
            if classification is None:
                counts["unlabeled"] += 1
                continue
            label, product = classification
            source_path = path.relative_to(source_root).as_posix()
            common = {"source_path": source_path, "label": label, "source": args.source, "product": product}
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
            except Exception as exc:  # Pillow raises SyntaxError, DecompressionBombError, etc., not only OSError
                counts["corrupt"] += 1
                reason = f"{type(exc).__name__}: {exc}".replace(str(source_root), "<input>")
                record(**common, status="corrupt", notes=reason[:240])
                continue
            digest = sha256(path)
            if digest in seen:
                first_label, first_product, first_path = seen[digest]
                notes = f"SHA-256 idêntico a {first_path}"
                if (first_label, first_product) != (label, product):
                    counts["conflict"] += 1
                    notes += (f"; CONFLITO: primeira ocorrência = {first_label}/{first_product}, "
                              f"esta = {label}/{product}; mantida a primeira")
                    print(f"Aviso: duplicata com rótulo/produto diferente: {source_path} vs {first_path}",
                          file=sys.stderr)
                counts["duplicate"] += 1
                record(**common, status="duplicate", sha256=digest, notes=notes)
                continue
            seen[digest] = (label, product, source_path)
            destination_dir = output_root / label / product
            destination_dir.mkdir(parents=True, exist_ok=True)
            suffix = path.suffix.lower()
            destination = destination_dir / f"{digest[:16]}{OUTPUT_EXTENSION.get(suffix, suffix)}"
            shutil.copy2(path, destination)
            record(**common, image_path=destination.relative_to(output_root).as_posix(),
                   status="accepted", sha256=digest)
            counts["copied"] += 1

    print(f"Concluído: {counts['copied']} imagens aceitas; {counts['corrupt']} corrompidas; "
          f"{counts['duplicate']} duplicadas ({counts['conflict']} com conflito de rótulo/produto); "
          f"{counts['unlabeled']} sem rótulo reconhecido; {counts['unsupported']} extensões ignoradas.")
    print(f"Manifesto: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
