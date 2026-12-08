"""Acha a data de validade no texto lido de uma embalagem (ADR 0004).

Regras fixas, sem IA: o OCR só entrega texto; aqui separamos validade de fabricação e de lote.
O resultado é sempre uma *sugestão*: a pessoa confirma ou corrige antes de salvar.

Convenções:
- Data só com mês e ano (ex.: "VAL 06/2027") vale até o último dia do mês.
- Ano com dois dígitos é 20AA.
- Se há mais de uma data de validade, a sugerida é a mais próxima (erra para o lado seguro).
"""
from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass
from datetime import date

VALIDADE, FABRICACAO, LOTE, INDEFINIDA = "validade", "fabricacao", "lote", "indefinida"

_MESES = {
    "JAN": 1, "FEV": 2, "FEB": 2, "MAR": 3, "ABR": 4, "APR": 4, "MAI": 5, "MAY": 5, "JUN": 6,
    "JUL": 7, "AGO": 8, "AUG": 8, "SET": 9, "SEP": 9, "OUT": 10, "OCT": 10, "NOV": 11,
    "DEZ": 12, "DEC": 12,
}
# Só a abreviação ou o nome inteiro do mês: "MAIS", "NOVO", "SETOR" e "MARCA" não são datas.
_MES_RE = (r"(?<![A-Z])(JAN|FEV|FEB|MAR|ABR|APR|MAI|MAY|JUN|JUL|AGO|AUG|SET|SEP|OUT|OCT|NOV|DEZ|DEC)"
           r"(?:(?<=JAN)EIRO|(?<=FEV)EREIRO|(?<=MAR)CO|(?<=ABR)IL|(?<=MAI)O|(?<=JUN)HO|(?<=JUL)HO"
           r"|(?<=AGO)STO|(?<=SET)EMBRO|(?<=OUT)UBRO|(?<=NOV)EMBRO|(?<=DEZ)EMBRO)?(?![A-Z])")

# Datas, da mais específica para a menos (a ordem importa: trechos já usados não são reaproveitados).
_COMPLETA = re.compile(r"(?<!\d)(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{4}|\d{2})(?!\d)")
# OCR às vezes perde o segundo separador em impressão matricial (ex.: "VAL01/0428" ou "V20.1225").
_COMPLETA_SEM_SEGUNDO_SEP = re.compile(r"(?<!\d)(\d{1,2})\s*[/.\-]\s*(\d{2})(\d{2})(?!\d)")
_NOMEADA = re.compile(rf"(?<!\d)(?:(\d{{1,2}})\s*[/.\-\s]?\s*)?{_MES_RE}\s*[/.\-\s]?\s*(\d{{4}}|\d{{2}})(?!\d)")
_MES_ANO = re.compile(r"(?<![\d/.\-])(\d{1,2})\s*([/.\-])\s*(\d{4}|\d{2})(?![\d/.\-]?\d)")

_KEYWORDS = [
    (VALIDADE, re.compile(r"\bVAL(?=\b|\d)|VALIDADE|VALID|VENC|VCTO|\bVTO\b|CONSUMIR|BEST\s*BEFORE|USE\s*BY|\bEXP\b|EXPIR|\bBB\b|(?<![A-Z0-9])V$")),
    (FABRICACAO, re.compile(r"FABRIC|\bFAB\b|\bMFG\b|\bMFD\b|MANUFACT|PRODUZIDO|\bPROD\b|ENVASE")),
    (LOTE, re.compile(r"\bLOTE\b|\bLOT\b|\bL\s*[:.]")),
]

# Cabeçalho com os dois rótulos juntos ("FAB/VAL:", "VAL: FAB:"): as datas vêm na mesma ordem.
_FAB = r"\bFAB[A-Z]*"
_VAL = r"\bVAL[A-Z]*"
_SEP = r"[\s.:]*(?:/|\\|\||-|\bE\b)?[\s.:]*"
_CABECALHOS = [
    (re.compile(_FAB + _SEP + _VAL), (FABRICACAO, VALIDADE)),
    (re.compile(_VAL + _SEP + _FAB), (VALIDADE, FABRICACAO)),
]


@dataclass(frozen=True)
class DataLida:
    tipo: str            # validade | fabricacao | lote | indefinida
    valor: date
    texto: str           # como apareceu no texto lido
    so_mes_ano: bool = False


@dataclass(frozen=True)
class ResultadoValidade:
    sugerida: date | None
    confianca: str       # "alta" | "media" | "baixa" | "nenhuma"
    motivo: str
    candidatas: tuple[DataLida, ...]


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return sem_acento.upper()


def _ano(s: str) -> int:
    return int(s) if len(s) == 4 else 2000 + int(s)


def _data(dia: int | None, mes: int, ano: int) -> tuple[date, bool] | None:
    """Monta a data; sem dia vale o último dia do mês. None se a data não existe."""
    if not (1 <= mes <= 12) or not (2000 <= ano <= 2099):
        return None
    if dia is None:
        return date(ano, mes, calendar.monthrange(ano, mes)[1]), True
    try:
        return date(ano, mes, dia), False
    except ValueError:
        return None


def _tem_rotulo_validade(
    linha: str, inicio: int, achados: list[tuple[int, int, date, bool]], tipo_linha_anterior: str | None
) -> bool:
    prev_end = max((y for _, y, _, _ in achados if y <= inicio), default=0)
    tipo = _ultima_palavra_chave(linha[prev_end:inicio])
    if tipo is None and prev_end == 0:
        tipo = tipo_linha_anterior
    return tipo == VALIDADE


def _achados_na_linha(linha: str, tipo_linha_anterior: str | None = None) -> list[tuple[int, int, date, bool]]:
    achados: list[tuple[int, int, date, bool]] = []

    def livre(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y, _, _ in achados)

    for m in _COMPLETA.finditer(linha):
        d = _data(int(m.group(1)), int(m.group(2)), _ano(m.group(3)))
        if d and livre(m.start(), m.end()):
            achados.append((m.start(), m.end(), d[0], False))
    for m in _COMPLETA_SEM_SEGUNDO_SEP.finditer(linha):
        if not _tem_rotulo_validade(linha, m.start(), achados, tipo_linha_anterior):
            continue
        d = _data(int(m.group(1)), int(m.group(2)), _ano(m.group(3)))
        if d and livre(m.start(), m.end()):
            achados.append((m.start(), m.end(), d[0], False))
    for m in _NOMEADA.finditer(linha):
        dia = int(m.group(1)) if m.group(1) else None
        d = _data(dia, _MESES[m.group(2)], _ano(m.group(3)))
        if d and livre(m.start(), m.end()):
            achados.append((m.start(), m.end(), d[0], d[1]))
    for m in _MES_ANO.finditer(linha):
        sep, ano_str = m.group(2), m.group(3)
        if len(ano_str) == 2 and sep != "/" and not _tem_rotulo_validade(
            linha, m.start(), achados, tipo_linha_anterior
        ):
            continue
        d = _data(None, int(m.group(1)), _ano(ano_str))
        if d and livre(m.start(), m.end()):
            achados.append((m.start(), m.end(), d[0], True))
    return sorted(achados)


def _ultima_palavra_chave(trecho: str) -> str | None:
    melhor: tuple[int, str] | None = None
    for tipo, rx in _KEYWORDS:
        for m in rx.finditer(trecho):
            if melhor is None or m.start() >= melhor[0]:
                melhor = (m.start(), tipo)
    return melhor[1] if melhor else None


def _cabecalho_duplo(trecho: str) -> tuple[str, str] | None:
    for rx, ordem in _CABECALHOS:
        if rx.search(trecho):
            return ordem
    return None


def extrair_datas(texto: str) -> list[DataLida]:
    """Todas as datas do texto, cada uma classificada pela palavra-chave que vem antes dela."""
    resultado: list[DataLida] = []
    tipo_linha_anterior: str | None = None
    cabecalho_anterior: tuple[str, str] | None = None
    for linha_original in texto.splitlines():
        linha = _normalizar(linha_original)
        achados = _achados_na_linha(linha, tipo_linha_anterior)
        ini = 0
        antes = linha[:achados[0][0]] if achados else linha
        cabecalho = _cabecalho_duplo(antes) or (cabecalho_anterior if _ultima_palavra_chave(antes) is None else None)
        for n, (inicio, fim, valor, so_mes_ano) in enumerate(achados):
            if cabecalho:  # com uma data só não dá para saber qual é: fica sem rótulo
                tipo = cabecalho[n] if len(achados) == 2 else None
            else:
                tipo = _ultima_palavra_chave(linha[ini:inicio])
                if tipo is None and ini == 0:
                    tipo = tipo_linha_anterior  # "VALIDADE" numa linha e a data na seguinte
            resultado.append(DataLida(tipo or INDEFINIDA, valor, linha[inicio:fim].strip(), so_mes_ano))
            ini = fim
        tipo_linha_anterior = None if achados else _ultima_palavra_chave(linha)
        cabecalho_anterior = None if achados else _cabecalho_duplo(linha)
    return resultado


def escolher_validade(texto: str) -> ResultadoValidade:
    """Sugere a data de validade. Nunca é definitiva: a tela pede confirmação."""
    cand = tuple(extrair_datas(texto))
    validades = sorted((c for c in cand if c.tipo == VALIDADE), key=lambda c: c.valor)
    if len(validades) == 1:
        return ResultadoValidade(validades[0].valor, "alta", "Data marcada como validade.", cand)
    if len(validades) > 1:
        return ResultadoValidade(validades[0].valor, "media",
                                 "Há mais de uma data de validade; sugerida a mais próxima. Confira.", cand)
    sem_tipo = [c for c in cand if c.tipo == INDEFINIDA]
    fabricacoes = [c for c in cand if c.tipo == FABRICACAO]
    if sem_tipo:
        posteriores = [c for c in sem_tipo if all(c.valor > f.valor for f in fabricacoes)]
        if posteriores:
            escolhida = max(posteriores, key=lambda c: c.valor)
            return ResultadoValidade(escolhida.valor, "baixa",
                                     "Nenhuma data veio marcada como validade; sugerida a última data sem rótulo.",
                                     cand)
    return ResultadoValidade(None, "nenhuma", "Não encontrei uma data de validade no texto lido.", cand)
