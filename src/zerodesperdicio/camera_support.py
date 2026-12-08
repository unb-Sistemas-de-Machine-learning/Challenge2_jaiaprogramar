"""Apoio da tela da câmera (ADR 0004): leitura de texto da embalagem e ligação com a despensa.

Sem Streamlit aqui, para testar sem interface. O app nunca afirma que um alimento é seguro.
"""
from __future__ import annotations

import io
import os
from dataclasses import replace

from .ingredients import ingredient_key
from .pantry import PantryItem

MODO_INDUSTRIALIZADO = "Produto industrializado"
MODO_HORTIFRUTI = "Fruta ou hortaliça"

AVISO_SEGURANCA = ("O app não garante que o alimento esteja próprio para consumo: "
                   "confira aparência, cheiro e textura e use logo.")

_ROTULO_STATUS = {
    "fresco": "foto: aparenta fresco",
    "consumir_urgente": "foto: consumir urgente",
}


def ocr_texto(imagem: bytes) -> tuple[str | None, str]:
    """Lê o texto da foto. Devolve (texto, nome do motor); texto None se não há motor instalado.

    O motor final sai da comparação medida do Vitor (RapidOCR × Tesseract × Claude).
    Enquanto isso, tenta RapidOCR e depois Tesseract; `ZD_OCR=rapidocr|tesseract` força um.
    """
    escolha = os.environ.get("ZD_OCR", "").strip().lower()
    if escolha in ("", "rapidocr"):
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            resultado, _ = RapidOCR()(imagem)
            linhas = [r[1] for r in (resultado or [])]
            return "\n".join(linhas), "RapidOCR"
        except ImportError:
            if escolha == "rapidocr":
                return None, "RapidOCR (não instalado)"
        except Exception:  # falha do motor nunca derruba a tela; sem escolha forçada, tenta o próximo
            if escolha == "rapidocr":
                return None, "RapidOCR (falhou nesta imagem)"
    if escolha in ("", "tesseract"):
        try:
            import pytesseract  # type: ignore
            from PIL import Image

            return pytesseract.image_to_string(Image.open(io.BytesIO(imagem)), lang="por"), "Tesseract"
        except (ImportError, OSError):
            pass
        except Exception:  # binário do tesseract ausente (TesseractNotFoundError)
            pass
    return None, "nenhum motor de OCR instalado"


def aplicar_foto_na_despensa(itens: list[PantryItem], nome: str, resultado, quantidade: str = "1 un") -> tuple[str, PantryItem | None]:
    """Aplica o resultado da foto de hortifrúti na despensa. Devolve (o que aconteceu, item).

    - Impróprio: nada entra; a tela sugere descarte.
    - Item já existe: a foto só pode *antecipar* a data (sobe a prioridade), nunca estender.
    - Item novo: entra com a data estimada pelo Agente de Visão (não é validade impressa).
    """
    if not resultado.apto_para_consumo:
        return "improprio", None
    chave = ingredient_key(nome)
    rotulo = _ROTULO_STATUS.get(resultado.status, "foto")
    for i, it in enumerate(itens):
        if ingredient_key(it.name) == chave:
            if resultado.sobe_prioridade and (it.expires_on is None or resultado.data_estimada < it.expires_on):
                itens[i] = replace(it, expires_on=resultado.data_estimada, alerta=rotulo)
                return "prioridade_aumentada", itens[i]
            return "sem_mudanca", it
    novo = PantryItem(nome.strip(), quantidade.strip() or "1 un", resultado.data_estimada, rotulo)
    itens.append(novo)
    return "adicionado", novo
