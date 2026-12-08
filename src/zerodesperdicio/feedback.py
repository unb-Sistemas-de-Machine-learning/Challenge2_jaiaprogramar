"""Correções das pessoas sobre a análise de frescor e o gatilho de retreino (ADR 0007).

Fica tudo local em `data/` (fora do git). A foto só é guardada quando a pessoa clica para dizer
como o alimento estava, e é regravada como JPEG, sem os metadados (GPS, aparelho).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import config

CORRECOES_PARA_RETREINAR = 50
JANELA = 30
TAXA_PARA_RETREINAR = 0.20


def pasta() -> Path:
    override = os.environ.get("ZD_FEEDBACK_DIR")
    return Path(override) if override else config.root() / "data" / "feedback" / "frescor"


def analises_file() -> Path:
    override = os.environ.get("ZD_VISION_LOG")
    return Path(override) if override else config.root() / "data" / "telemetry" / "vision.jsonl"


def foto_id(imagem: bytes) -> str:
    return hashlib.sha256(imagem).hexdigest()[:16]


def _agora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _anexar(caminho: Path, entrada: dict) -> None:
    try:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entrada, ensure_ascii=False) + "\n")
    except OSError:
        pass  # monitoramento nunca derruba a tela


def _ler(caminho: Path) -> list[dict]:
    try:
        linhas = caminho.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    saida = []
    for linha in linhas:
        try:
            item = json.loads(linha)
        except ValueError:
            continue
        if isinstance(item, dict):
            saida.append(item)
    return saida


def registrar_analise(foto: str, status: str, confianca: float, versao: int | None, ms: float) -> None:
    _anexar(analises_file(), {"quando": _agora(), "foto": foto, "status": status,
                              "confianca": round(confianca, 4), "versao": versao, "ms": round(ms, 1)})


def registrar_correcao(imagem: bytes, status_previsto: str, rotulo_certo: str) -> None:
    """`rotulo_certo`: "fresco", "semi" (passando, usar logo) ou "estragado"."""
    esperado = {"fresco": "fresco", "semi": "consumir_urgente", "estragado": "improprio_para_consumo"}
    ident = foto_id(imagem)
    destino = pasta()
    destino.mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(imagem)).convert("RGB").save(destino / f"{ident}.jpg", format="JPEG", quality=92)
    _anexar(destino / "correcoes.jsonl", {
        "quando": _agora(), "foto": ident, "imagem": f"{ident}.jpg", "status_previsto": status_previsto,
        "rotulo_certo": rotulo_certo, "acertou": status_previsto == esperado[rotulo_certo],
    })


def situacao(treinado_em: str | None = None) -> dict:
    """Números para a aba Monitoramento e a decisão: está na hora de retreinar?"""
    analises = _ler(analises_file())
    ultimas = {c["foto"]: c for c in _ler(pasta() / "correcoes.jsonl") if "foto" in c}
    erradas = [c for c in ultimas.values() if c.get("acertou") is False]
    novas = [c for c in erradas if treinado_em is None or str(c.get("quando", "")) > treinado_em]
    janela = [a.get("foto") for a in analises[-JANELA:]]
    taxa = None
    if len(janela) == JANELA:
        ruins = {c["foto"] for c in erradas}
        taxa = sum(f in ruins for f in janela) / JANELA
    motivo = ""
    if len(novas) >= CORRECOES_PARA_RETREINAR:
        motivo = f"{len(novas)} correções novas desde o último treino"
    elif taxa is not None and taxa > TAXA_PARA_RETREINAR and novas:
        motivo = f"{taxa:.0%} das últimas {JANELA} análises foram corrigidas"
    return {"analises": len(analises), "correcoes": len(ultimas), "erradas": len(erradas),
            "novas": len(novas), "taxa_correcao_30": taxa, "retreinar": bool(motivo), "motivo": motivo}
