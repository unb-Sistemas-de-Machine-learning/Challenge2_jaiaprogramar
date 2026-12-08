"""Avaliação comparativa de motores de OCR (RapidOCR × Tesseract × Claude) na leitura de validade.

Métrica principal (Semana 5): acerto exato da data de validade (`sugerida == esperada`),
após aplicar as regras determinísticas de `validade.escolher_validade` ao texto extraído.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable

from zerodesperdicio.camera_support import ocr_texto
from zerodesperdicio.validade import escolher_validade

MOTORES_PADRAO = ("rapidocr", "tesseract", "claude")


@dataclass(frozen=True)
class GabaritoItem:
    arquivo: str
    validade: date | None
    observacao: str = ""


def _parse_data(valor: str | None) -> date | None:
    if not valor or not str(valor).strip():
        return None
    texto = str(valor).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(texto, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Formato de data inválido no gabarito: {texto!r} (use YYYY-MM-DD ou DD/MM/YYYY)")


def carregar_gabarito(caminho: Path) -> list[GabaritoItem]:
    """Carrega o gabarito de validades a partir de JSON ou CSV."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"Gabarito não encontrado: {caminho}")

    if caminho.suffix.lower() == ".json":
        bruto = json.loads(caminho.read_text(encoding="utf-8"))
        if not isinstance(bruto, list):
            raise ValueError("O gabarito JSON deve ser uma lista de objetos {arquivo, validade}.")
        return [
            GabaritoItem(
                arquivo=str(row["arquivo"]).strip(),
                validade=_parse_data(row.get("validade")),
                observacao=str(row.get("observacao", "")),
            )
            for row in bruto
        ]

    if caminho.suffix.lower() == ".csv":
        with caminho.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [
                GabaritoItem(
                    arquivo=str(row["arquivo"]).strip(),
                    validade=_parse_data(row.get("validade")),
                    observacao=str(row.get("observacao", "")),
                )
                for row in reader
            ]

    raise ValueError(f"Extensão de gabarito não suportada: {caminho.suffix} (use .json ou .csv)")


def _motor_indisponivel(motor_rotulo: str) -> bool:
    rotulo = motor_rotulo.lower()
    return any(termo in rotulo for termo in ("sem credencial", "não instalado", "nenhum motor"))


def avaliar_motor(
    motor: str,
    itens: list[GabaritoItem],
    pasta_imagens: Path,
    ocr_fn: Callable[[bytes, str], tuple[str | None, str]] | None = None,
) -> dict:
    """Avalia um motor de OCR em todas as fotos do gabarito."""
    pasta_imagens = Path(pasta_imagens)
    fn = ocr_fn or (lambda img, m: ocr_texto(img, motor=m))

    detalhes: list[dict] = []
    acertos = 0
    sem_leitura = 0
    erros = 0
    latencias: list[float] = []
    motor_rotulo = motor

    for item in itens:
        img_path = pasta_imagens / item.arquivo
        if not img_path.is_file():
            raise FileNotFoundError(f"Imagem do gabarito não encontrada: {img_path}")
        foto = img_path.read_bytes()

        t0 = time.perf_counter()
        texto, motor_rotulo = fn(foto, motor)
        ms = (time.perf_counter() - t0) * 1000.0
        if texto is None and _motor_indisponivel(motor_rotulo):
            return {
                "motor": motor,
                "motor_rotulo": motor_rotulo,
                "avaliado": False,
                "total": len(itens),
                "acertos_exatos": 0,
                "acerto_exato": None,
                "sem_leitura": 0,
                "erros": 0,
                "latencia_media_ms": None,
                "detalhes": [],
            }
        latencias.append(ms)

        res = escolher_validade(texto) if texto else None
        predita = res.sugerida if res else None
        confianca = res.confianca if res else "nenhuma"
        acerto = predita == item.validade

        if acerto:
            acertos += 1
        elif predita is None:
            sem_leitura += 1
        else:
            erros += 1

        detalhes.append({
            "arquivo": item.arquivo,
            "esperada": item.validade.isoformat() if item.validade else None,
            "predita": predita.isoformat() if predita else None,
            "acerto": acerto,
            "confianca": confianca,
            "ms": round(ms, 1),
            "motor_retorno": motor_rotulo,
            "texto_lido": texto,
        })

    total = len(itens)
    return {
        "motor": motor,
        "motor_rotulo": motor_rotulo,
        "avaliado": True,
        "total": total,
        "acertos_exatos": acertos,
        "acerto_exato": round(acertos / total, 4) if total else 0.0,
        "sem_leitura": sem_leitura,
        "erros": erros,
        "latencia_media_ms": round(sum(latencias) / total, 1) if total else 0.0,
        "detalhes": detalhes,
    }


def comparar_motores(
    motores: Iterable[str],
    gabarito_path: Path,
    imagens_dir: Path,
    output_path: Path | None = None,
    ocr_fn: Callable[[bytes, str], tuple[str | None, str]] | None = None,
) -> dict:
    """Executa a comparação entre motores e grava o relatório JSON."""
    itens = carregar_gabarito(gabarito_path)
    resultados = {m: avaliar_motor(m, itens, imagens_dir, ocr_fn=ocr_fn) for m in motores}
    avaliados = [r for r in resultados.values() if r.get("avaliado", True)]
    nao_avaliados = [
        {"motor": r["motor"], "motivo": r["motor_rotulo"]}
        for r in resultados.values()
        if not r.get("avaliado", True)
    ]

    ranking = sorted(
        avaliados,
        key=lambda r: (-r["acerto_exato"], r["latencia_media_ms"]),
    )
    relatorio = {
        "gabarito": str(gabarito_path),
        "pasta_imagens": str(imagens_dir),
        "total_imagens": len(itens),
        "melhor_motor": ranking[0]["motor"] if ranking else None,
        "ranking": [
            {
                "motor": r["motor"],
                "acerto_exato": r["acerto_exato"],
                "acertos_exatos": r["acertos_exatos"],
                "sem_leitura": r["sem_leitura"],
                "erros": r["erros"],
                "latencia_media_ms": r["latencia_media_ms"],
            }
            for r in ranking
        ],
        "nao_avaliados": nao_avaliados,
        "motores": resultados,
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")
    return relatorio
