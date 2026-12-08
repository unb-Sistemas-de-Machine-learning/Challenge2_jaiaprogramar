"""Recria numa máquina nova as versões em produção, sem retreinar.

O registro do MLflow é local. Os relatórios vêm do git e os arquivos (dados e modelo) do `dvc pull`;
aqui cada um vira candidata e passa pelo portão. Quem já tem produção não é mexido.
"""
from __future__ import annotations

import json

from zerodesperdicio import config
from zerodesperdicio.mlops import documentos, frescor, rag, registry
from zerodesperdicio.mlops import gates as gates_mod
from zerodesperdicio.rag_config import RagConfig

_NOMES = {m: m for m in ("zd-rag-receitas", "zd-frescor", "zd-rag-documentos")}


class _Falta(Exception):
    pass


def _json(caminho) -> dict:
    if not caminho.is_file():
        raise _Falta(f"falta {caminho.relative_to(config.root())}: rode `dvc pull` e os índices (README)")
    return json.loads(caminho.read_text(encoding="utf-8"))


def _receitas(nome: str) -> registry.Version:
    res = _json(config.reports_dir() / "retrieval_eval.json")
    indice = _json(config.index_dir() / "index_manifest.json")
    if indice.get("count") != res.get("corpus_size"):
        raise _Falta(f"o relatório é de outra base ({res.get('corpus_size')} receitas; o índice tem "
                     f"{indice.get('count')}): use `dvc pull` ou avalie de novo com `make eval`")
    return rag.register_candidate(res, RagConfig(), indice["recipes_sha256"], model=nome)


def _frescor(nome: str) -> registry.Version:
    modelo = config.root() / "models" / "frescor" / "classificador.joblib"
    if not modelo.is_file():
        raise _Falta("falta models/frescor/classificador.joblib: rode `dvc pull`")
    return frescor.register_candidate(config.reports_dir() / "frescor_eval.json", modelo, model=nome)


def _documentos(nome: str) -> registry.Version:
    from zerodesperdicio.docs_index import WEIGHTS
    from zerodesperdicio.docs_pipeline import sha256

    res = _json(config.reports_dir() / "docs_retrieval_eval.json")
    trechos = config.docs_chunks_path()
    if not trechos.is_file():
        raise _Falta("faltam os trechos dos documentos: rode `dvc pull`")
    with trechos.open(encoding="utf-8") as f:
        n = sum(1 for linha in f if linha.strip())
    respostas = res["answers"]
    params = {"pesos": json.dumps(WEIGHTS), "k_trechos": str(respostas["k"]),
              "prompt_versao": respostas["prompt_versao"], "prompt_hash": respostas["prompt_hash"],
              "respostas_por": respostas["origem"], "trechos": str(n)}
    return documentos.register_candidate(res, params, sha256(trechos), model=nome)


_MONTAR = {"zd-rag-receitas": _receitas, "zd-frescor": _frescor, "zd-rag-documentos": _documentos}


def restaurar(*, by: str, nomes: dict[str, str] | None = None) -> dict[str, str]:
    """Devolve o que aconteceu com cada modelo. `nomes` troca o nome no registro (testes)."""
    nomes = nomes or _NOMES
    portoes = gates_mod.load_gates()
    saida = {}
    for modelo, montar in _MONTAR.items():
        nome = nomes[modelo]
        atual = registry.production(nome)
        if atual is not None:
            saida[modelo] = f"já tem produção (v{atual.version}); nada a fazer"
            continue
        try:
            versao = montar(nome).version
        except (_Falta, registry.RegistryError, OSError, KeyError, ValueError) as e:
            saida[modelo] = f"não restaurado: {e}"
            continue
        r = registry.promote(nome, versao, by=by, reason="restauração a partir dos relatórios versionados",
                             gates=portoes)
        saida[modelo] = (f"produção = v{versao}" if r.aprovado
                         else f"recusado pelo portão: {'; '.join(r.razoes)}")
    return saida
