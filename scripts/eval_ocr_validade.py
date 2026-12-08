#!/usr/bin/env python3
"""Compara RapidOCR × Tesseract × Claude (visão) na leitura da data de validade."""
from __future__ import annotations

import argparse
from pathlib import Path

from zerodesperdicio.vision.ocr_eval import MOTORES_PADRAO, comparar_motores


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark de OCR para leitura de validade.")
    parser.add_argument("--gabarito", type=Path, default=Path("data/validade_eval/gabarito.json"))
    parser.add_argument("--imagens", type=Path, default=Path("data/validade_eval/imagens"))
    parser.add_argument("--motores", nargs="+", default=list(MOTORES_PADRAO))
    parser.add_argument("--saida", type=Path, default=Path("reports/ocr_validade_eval.json"))
    args = parser.parse_args()

    relatorio = comparar_motores(args.motores, args.gabarito, args.imagens, output_path=args.saida)

    print(f"\nBenchmark de OCR ({relatorio['total_imagens']} imagens):")
    print(f"{'Motor':<12} | {'Acerto exato':<14} | {'Sem leitura':<11} | {'Erros':<5} | {'Latência (ms)':<13}")
    print("-" * 68)
    for r in relatorio["ranking"]:
        pct = f"{r['acerto_exato']:.1%} ({r['acertos_exatos']}/{relatorio['total_imagens']})"
        print(
            f"{r['motor']:<12} | {pct:<14} | {r['sem_leitura']:<11} | {r['erros']:<5} | {r['latencia_media_ms']:<13.1f}"
        )
    if relatorio.get("nao_avaliados"):
        nomes = ", ".join(f"{n['motor']} ({n['motivo']})" for n in relatorio["nao_avaliados"])
        print(f"\nNão avaliados (fora do ranking): {nomes}")
    print(f"\nMelhor motor: {relatorio['melhor_motor']}")
    print(f"Relatório salvo em: {args.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
