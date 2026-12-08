"""Apoio da tela da câmera (ADR 0004): leitura de texto da embalagem e ligação com a despensa.

Sem Streamlit aqui, para testar sem interface. O app nunca afirma que um alimento é seguro.
"""
from __future__ import annotations

import base64
import io
import os
from dataclasses import replace

from .ingredients import ingredient_key
from .pantry import PantryItem
from .validade import escolher_validade

MODO_INDUSTRIALIZADO = "Produto industrializado"
MODO_HORTIFRUTI = "Fruta ou hortaliça"

AVISO_SEGURANCA = ("O app não garante que o alimento esteja próprio para consumo: "
                   "confira aparência, cheiro e textura e use logo.")

_ROTULO_STATUS = {
    "fresco": "foto: aparenta fresco",
    "consumir_urgente": "foto: consumir urgente",
}


def _detectar_mime(imagem: bytes) -> str:
    """Detecta o media_type da imagem pelos magic bytes (fallback para image/jpeg)."""
    if imagem.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if imagem.startswith(b"RIFF") and imagem[8:12] == b"WEBP":
        return "image/webp"
    if imagem.startswith(b"GIF8"):
        return "image/gif"
    return "image/jpeg"


_MAX_CLAUDE_B64_BYTES = 9_500_000


def _preparar_imagem_claude(imagem: bytes, max_b64_bytes: int = _MAX_CLAUDE_B64_BYTES) -> bytes:
    """Reduz a imagem se o base64 ultrapassar o limite da API (10 MB)."""
    if len(base64.standard_b64encode(imagem)) <= max_b64_bytes:
        return imagem
    from PIL import Image

    img = Image.open(io.BytesIO(imagem)).convert("RGB")
    lado_max = 2048
    for _ in range(5):
        copia = img.copy()
        copia.thumbnail((lado_max, lado_max), Image.Resampling.LANCZOS)
        for qualidade in (85, 70, 55):
            buf = io.BytesIO()
            copia.save(buf, format="JPEG", quality=qualidade)
            dados = buf.getvalue()
            if len(base64.standard_b64encode(dados)) <= max_b64_bytes:
                return dados
        lado_max = int(lado_max * 0.7)
    return dados


def _ocr_claude(imagem: bytes) -> tuple[str | None, str]:
    """Lê o texto e datas da embalagem usando Claude (visão)."""
    try:
        from dotenv import load_dotenv
        import anthropic

        from . import config
        from .llm import DEFAULT_MODEL

        load_dotenv(config.root() / ".env", override=False)
        client = anthropic.Anthropic(timeout=60.0, max_retries=1)
        if not (client.api_key or getattr(client, "auth_token", None) or getattr(client, "credentials", None)):
            return None, "Claude (sem credencial)"
        model = os.environ.get("ZD_LLM_MODEL", DEFAULT_MODEL)
        imagem_envio = _preparar_imagem_claude(imagem)
        b64 = base64.standard_b64encode(imagem_envio).decode("ascii")
        resp = client.messages.create(
            model=model,
            max_tokens=16000,
            output_config={"effort": "low"},
            system=(
                "Você faz OCR de embalagens de alimentos. Transcreva exatamente os textos "
                "relacionados a datas e identificação (VAL, VALIDADE, FAB, FABRICAÇÃO, LOTE, "
                "EXP, BEST BEFORE, USE BY) e as datas visíveis, uma por linha, sem inventar dados."
            ),
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": _detectar_mime(imagem_envio), "data": b64},
                    },
                    {"type": "text", "text": "Transcreva as datas e rótulos (validade, fabricação, lote) visíveis."},
                ],
            }],
        )
        texto = "".join(b.text for b in resp.content if b.type == "text").strip()
        return (texto or None), "Claude"
    except ImportError:
        return None, "Claude (anthropic não instalado)"
    except Exception:
        return None, "Claude (falhou nesta imagem)"


def _normalizar_orientacao(imagem: bytes) -> bytes:
    """Aplica rotação EXIF de fotos de celular quando houver; devolve original se falhar."""
    try:
        from PIL import Image, ImageOps

        img = Image.open(io.BytesIO(imagem))
        exif = img.getexif()
        if not exif or exif.get(274, 1) == 1:  # 274 = Orientation
            return imagem
        corrigida = ImageOps.exif_transpose(img)
        buf = io.BytesIO()
        corrigida.save(buf, format=img.format or "JPEG")
        return buf.getvalue()
    except Exception:
        return imagem


def _para_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _realcar_imagem(img):
    """Pré-processamento leve para impressão matricial/baixo contraste: contraste, nitidez e upscale moderado."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    base = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
    base = ImageEnhance.Contrast(base).enhance(1.8)
    base = base.filter(ImageFilter.SHARPEN)
    w, h = base.size
    escala = 1.5 if max(w, h) <= 950 else max(1.0, 1400.0 / max(w, h))
    if escala > 1.05:
        base = base.resize((int(w * escala), int(h * escala)), Image.Resampling.LANCZOS)
    return base


def _tentar_com_variantes(imagem: bytes, leitor) -> str:
    """Roda o leitor no original; se não achar data, tenta rotações (90/270/180) e realce."""
    melhor_texto = leitor(imagem)
    if melhor_texto and escolher_validade(melhor_texto).sugerida is not None:
        return melhor_texto

    try:
        from PIL import Image

        base = Image.open(io.BytesIO(imagem))
        base.load()
    except Exception:
        return melhor_texto

    melhor_angulo = 0
    for angulo in (90, 270, 180):
        texto = leitor(_para_bytes(base.rotate(angulo, expand=True)))
        if texto and escolher_validade(texto).sugerida is not None:
            return texto
        if len(texto) > len(melhor_texto):
            melhor_texto = texto
            melhor_angulo = angulo

    realcada = _realcar_imagem(base if melhor_angulo == 0 else base.rotate(melhor_angulo, expand=True))
    texto = leitor(_para_bytes(realcada))
    if texto and escolher_validade(texto).sugerida is not None:
        return texto
    if len(texto) > len(melhor_texto):
        melhor_texto = texto

    return melhor_texto


def ocr_texto(imagem: bytes, motor: str | None = None) -> tuple[str | None, str]:
    """Lê o texto da foto. Devolve (texto, nome do motor); texto None se não há motor instalado.

    O motor final sai da comparação medida do Vitor (RapidOCR × Tesseract × Claude).
    Enquanto isso, tenta RapidOCR e depois Tesseract; `ZD_OCR=rapidocr|tesseract|claude`
    (ou o parâmetro `motor`) força um motor específico.
    """
    imagem = _normalizar_orientacao(imagem)
    escolha = (motor if motor is not None else os.environ.get("ZD_OCR", "")).strip().lower()
    if escolha in ("", "rapidocr"):
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            engine = RapidOCR()

            def _ler_rapid(buf: bytes) -> str:
                resultado, _ = engine(buf)
                return "\n".join(r[1] for r in (resultado or []))

            return _tentar_com_variantes(imagem, _ler_rapid), "RapidOCR"
        except ImportError:
            if escolha == "rapidocr":
                return None, "RapidOCR (não instalado)"
        except Exception:  # falha do motor nunca derruba a tela; sem escolha forçada, tenta o próximo
            if escolha == "rapidocr":
                return None, "RapidOCR (falhou nesta imagem)"
    if escolha in ("", "tesseract"):
        try:
            import shutil
            import pytesseract  # type: ignore
            from PIL import Image

            if not shutil.which("tesseract"):
                win_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                if os.path.isfile(win_tess):
                    pytesseract.pytesseract.tesseract_cmd = win_tess

            def _ler_tess(buf: bytes) -> str:
                img = Image.open(io.BytesIO(buf))
                try:
                    return pytesseract.image_to_string(img, lang="por")
                except pytesseract.TesseractError:
                    return pytesseract.image_to_string(img)

            return _tentar_com_variantes(imagem, _ler_tess), "Tesseract"
        except (ImportError, OSError):
            if escolha == "tesseract":
                return None, "Tesseract (não instalado)"
        except Exception:  # binário do tesseract ausente (TesseractNotFoundError)
            if escolha == "tesseract":
                return None, "Tesseract (falhou nesta imagem)"
    if escolha == "claude":
        return _ocr_claude(imagem)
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
