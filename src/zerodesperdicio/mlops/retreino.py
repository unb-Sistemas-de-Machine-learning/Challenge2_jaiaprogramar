"""Retreino do zd-frescor com a base AgriFreshNET (DVC) e as correções das pessoas.

Diferenças para o treino inicial (`vision.train_classifier`), que continua valendo para as
amostras pequenas:
- a base tem cópias aumentadas da mesma foto, então a divisão é por **foto original** (hash do
  nome sem o prefixo `aug_N_`): nenhuma cópia de uma foto de teste entra no treino;
- o teste usa só fotos originais e é estável: acrescentar fotos não muda de lado as antigas;
- as imagens são lidas uma a uma e os embeddings ficam em cache (a base não cabe na memória);
- as correções feitas no app entram **só no treino**.

O relatório tem o mesmo formato de `reports/vision_eval.json`, para o registro reaproveitar.
O classificador é uma regressão logística sobre CLIP, com 2 classes (fresco e estragado) por padrão.
Com `tres_classes` (`make retrain CLASSES=3`) são 3: fresco, passando e estragado, uma para cada
estado da tela. Regularização e pesos são escolhidos a cada treino numa validação separada do treino.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from zerodesperdicio import config
from zerodesperdicio.vision.train_classifier import decidir_estado

_AUMENTO = re.compile(r"^(?:aug_\d+_)+", re.IGNORECASE)
_ESTAGIO = re.compile(r"(?:^|/)(semi[\s_]*fresh|fresh|rotten)", re.IGNORECASE)
_ESTADOS = ("fresco", "consumir_urgente", "improprio_para_consumo")
_CLASSE_DO_ESTAGIO = {"fresh": 0, "semi fresh": 1, "rotten": 2}
_PESOS_NAO_FRESCO_3 = (1.0, 2.0, 3.0)  # peso de "passando" e "estragado" na escolha com 3 classes
_FRACAO_TESTE = 20  # %
_PADRAO = "padrao"
GRADE_C = (1.0, 10.0, 30.0, 100.0, 300.0)  # regularização: os embeddings são normalizados e C=1 é forte demais
_RECALL_MINIMO_NA_VALIDACAO = 0.90
_PESOS = {0: 1.0, 1: 2.0}  # deixar passar um estragado custa o dobro (mesma escolha do treino inicial)


@dataclass(frozen=True)
class Amostra:
    arquivo: str   # relativo à base
    rotulo: int    # 0 fresco, 1 estragado
    grupo: str     # foto original
    aumentada: bool
    estagio: str   # fresh | semi fresh | rotten | ""
    chave: str     # identifica o conteúdo (cache de embeddings)


def grupo_da_foto(caminho_de_origem: str) -> str:
    pasta, _, nome = caminho_de_origem.rpartition("/")
    return f"{pasta}/{_AUMENTO.sub('', nome)}".lower()


def ler_manifesto(base: Path) -> list[Amostra]:
    caminho = Path(base) / "manifest.csv"
    if not caminho.is_file():
        raise ValueError(f"Não achei {caminho}: rode `dvc pull` para baixar a base de frescor.")
    amostras = []
    with caminho.open(newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha.get("status", "accepted") != "accepted":
                continue
            origem = linha.get("source_path") or linha["image_path"]
            estagio = _ESTAGIO.search(origem)
            amostras.append(Amostra(
                arquivo=linha["image_path"],
                rotulo=1 if linha["label"] == "produto_estragado" else 0,
                grupo=grupo_da_foto(origem),
                aumentada=bool(_AUMENTO.match(origem.rsplit("/", 1)[-1])),
                estagio=re.sub(r"[\s_]+", " ", estagio.group(1).lower()) if estagio else "",
                chave=linha.get("sha256") or linha["image_path"],
            ))
    return sorted(amostras, key=lambda a: a.arquivo)


def _no_teste(grupo: str) -> bool:
    return int(hashlib.sha256(grupo.encode("utf-8")).hexdigest(), 16) % 100 < _FRACAO_TESTE


def dividir(amostras: list[Amostra]) -> tuple[list[Amostra], list[Amostra]]:
    ordenadas = sorted(amostras, key=lambda a: a.arquivo)
    treino = [a for a in ordenadas if not _no_teste(a.grupo)]
    teste = [a for a in ordenadas if _no_teste(a.grupo) and not a.aumentada]
    return treino, teste


def ler_correcoes(pasta: Path, *, tres_classes: bool = False) -> list[tuple[Path, int]]:
    """Fotos corrigidas no app: (arquivo, rótulo certo). Linhas ou arquivos ruins são ignorados.

    Rótulos: "fresco", "semi" (passando) e "estragado". Com 2 classes, "semi" conta como estragado.
    """
    rotulos = {"fresco": 0, "semi": 1, "estragado": 2 if tres_classes else 1}
    registro = Path(pasta) / "correcoes.jsonl"
    if not registro.is_file():
        return []
    certas: dict[str, int] = {}
    for linha in registro.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(linha)
            nome, rotulo = Path(item["imagem"]).name, rotulos[item["rotulo_certo"]]
        except (ValueError, KeyError, TypeError):
            continue
        certas[nome] = rotulo  # a correção mais recente da mesma foto vale
    return [(Path(pasta) / n, r) for n, r in sorted(certas.items()) if (Path(pasta) / n).is_file()]


def _embeddings(caminhos: list[Path], chaves: list[str], extrator, cache: Path | None) -> np.ndarray:
    guardados: dict[str, np.ndarray] = {}
    if cache and cache.is_file():
        with np.load(cache) as dados:
            guardados = dict(zip(dados["chaves"].tolist(), dados["vetores"]))
    novos = 0
    for i, (caminho, chave) in enumerate(zip(caminhos, chaves), start=1):
        if chave not in guardados:
            guardados[chave] = np.asarray(extrator.extract_image_embedding(caminho), dtype=np.float32)
            novos += 1
            if novos % 1000 == 0:
                print(f"  embeddings: {i}/{len(caminhos)}", flush=True)
    if cache and novos:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, chaves=np.array(list(guardados)), vetores=np.array(list(guardados.values())))
    return np.array([guardados[c] for c in chaves])


def _metricas(real: np.ndarray, previsto: np.ndarray) -> dict[str, float]:
    return {
        "acuracia": float(np.mean(real == previsto)),
        "f1_macro": float(f1_score(real, previsto, average="macro", zero_division=0)),
        "f1_fresco": float(f1_score(real, previsto, pos_label=0, zero_division=0)),
        "f1_estragado": float(f1_score(real, previsto, pos_label=1, zero_division=0)),
        "recall_estragado": float(recall_score(real, previsto, pos_label=1, zero_division=0)),
    }


def _estados_previstos(modelo, x: np.ndarray) -> list[str]:
    """O que a tela mostraria para cada foto (mesma função do app)."""
    return [decidir_estado(p, modelo.classes_) for p in modelo.predict_proba(x)]


def _fracoes(estados: list[str]) -> dict[str, float]:
    conta = Counter(estados)
    return {k: round(conta.get(k, 0) / len(estados), 4) for k in _ESTADOS} if estados else {}


def _nao_fresco(estados: list[str]) -> np.ndarray:
    return np.array([int(e != "fresco") for e in estados])


def _f1_tres_estados(reais: list[Amostra], estados: list[str]) -> float:
    certos = [_ESTADOS[_CLASSE_DO_ESTAGIO[a.estagio]] for a in reais]
    return float(f1_score(certos, estados, labels=list(_ESTADOS), average="macro", zero_division=0))


def _classificador(c: float, pesos: dict[int, float] | None = None) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=3000, random_state=42, class_weight=pesos or _PESOS)


def escolher_c(validacao: list[dict]) -> float:
    """Maior F1 macro entre os que mantêm o recall de estragado; se nenhum mantém, o de maior recall."""
    return _melhor(validacao, "f1_macro", _RECALL_MINIMO_NA_VALIDACAO)["C"]


def _melhor(linhas: list[dict], criterio: str, recall_minimo: float) -> dict:
    seguros = [v for v in linhas if v["recall_estragado"] >= recall_minimo]
    if seguros:
        return max(seguros, key=lambda v: v[criterio])
    return max(linhas, key=lambda v: v["recall_estragado"])


def _tem_tres_classes(amostras: list[Amostra]) -> bool:
    estagios = {a.estagio for a in amostras}
    return estagios == set(_CLASSE_DO_ESTAGIO)


def _selecionar(treino: list[Amostra], x: np.ndarray, tres: bool) -> dict:
    """Escolhe C (e, com 3 classes, os pesos) numa validação tirada do treino, por foto original.

    O teste não participa. Com 3 classes, o recall de "não fresco" na validação não pode ficar mais
    de 1 ponto abaixo do que o modelo de 2 classes consegue nas mesmas fotos (a mesma folga do portão).
    """
    na_validacao = np.array([int(hashlib.sha256(f"val:{a.grupo}".encode()).hexdigest(), 16) % 100 < 25
                             for a in treino])
    ajuste = ~na_validacao
    validacao = na_validacao & np.array([not a.aumentada for a in treino])
    y = np.array([a.rotulo for a in treino])
    base = {"C": 1.0, "peso_nao_fresco": 2.0, "n_validacao": 0, "validacao": []}
    if len(set(y[ajuste])) < 2 or len(set(y[validacao])) < 2:
        return base
    binario = []
    for c in GRADE_C:
        m = _metricas(y[validacao], _classificador(c).fit(x[ajuste], y[ajuste]).predict(x[validacao]))
        binario.append({"C": c, "f1_macro": m["f1_macro"], "recall_estragado": m["recall_estragado"]})
    n = int(validacao.sum())
    if not tres:
        return {**base, "C": escolher_c(binario), "n_validacao": n, "validacao": binario}

    referencia = _melhor(binario, "f1_macro", _RECALL_MINIMO_NA_VALIDACAO)
    minimo = referencia["recall_estragado"] - 0.01
    y3 = np.array([_CLASSE_DO_ESTAGIO[a.estagio] for a in treino])
    reais = [a for a, v in zip(treino, validacao) if v]
    linhas = []
    for peso in _PESOS_NAO_FRESCO_3:
        for c in GRADE_C:
            modelo = _classificador(c, {0: 1.0, 1: peso, 2: peso}).fit(x[ajuste], y3[ajuste])
            estados = _estados_previstos(modelo, x[validacao])
            m = _metricas(y[validacao], _nao_fresco(estados))
            linhas.append({"C": c, "peso_nao_fresco": peso, "f1_macro": m["f1_macro"],
                           "recall_estragado": m["recall_estragado"],
                           "f1_macro_3_estados": _f1_tres_estados(reais, estados)})
    escolhido = _melhor(linhas, "f1_macro_3_estados", minimo)
    return {"C": escolhido["C"], "peso_nao_fresco": escolhido["peso_nao_fresco"], "recall_minimo": minimo,
            "n_validacao": n, "validacao": linhas}


def _linha_de_base_clip(extrator, caminhos: list[Path]) -> list[int]:
    """CLIP sem treino (zero-shot), a mesma comparação do treino inicial."""
    return [1 if extrator.predict(c).status == "começando a estragar" else 0 for c in caminhos]


def treinar(
    base: Path,
    saida_modelo: Path,
    saida_relatorio: Path,
    *,
    extrator=None,
    linha_de_base=_PADRAO,
    pasta_correcoes: Path | None = None,
    pasta_amostras: Path | None = None,
    cache: Path | None = None,
    tres_classes: bool = False,
) -> dict:
    """Treina e avalia. `tres_classes` (opcional) usa fresco / passando / estragado em vez de 2 classes."""
    if extrator is None:
        from zerodesperdicio.vision.clip_zero_shot import CLIPZeroShotClassifier
        extrator = CLIPZeroShotClassifier()
    base = Path(base)
    amostras = ler_manifesto(base)
    treino, teste = dividir(amostras)
    if len({a.rotulo for a in treino}) < 2 or len({a.rotulo for a in teste}) < 2:
        raise ValueError("Base insuficiente: treino e teste precisam ter fotos frescas e estragadas.")
    tres = tres_classes
    if tres and not _tem_tres_classes(amostras):
        raise ValueError("Para 3 classes a base precisa ter os três estágios (Fresh, Semi Fresh e Rotten).")
    correcoes = ler_correcoes(pasta_correcoes, tres_classes=tres) if pasta_correcoes else []

    usados = treino + teste
    vetores = _embeddings([base / a.arquivo for a in usados], [a.chave for a in usados], extrator, cache)
    x_treino, x_teste = vetores[:len(treino)], vetores[len(treino):]
    y_treino = [_CLASSE_DO_ESTAGIO[a.estagio] if tres else a.rotulo for a in treino]
    selecao = _selecionar(treino, x_treino, tres)
    if correcoes:
        extra = _embeddings([c for c, _ in correcoes],
                            [hashlib.sha256(c.read_bytes()).hexdigest() for c, _ in correcoes], extrator, cache)
        x_treino = np.vstack([x_treino, extra])
        y_treino += [r for _, r in correcoes]

    peso = selecao["peso_nao_fresco"]
    modelo = _classificador(selecao["C"], {0: 1.0, 1: peso, 2: peso} if tres else None)
    modelo.fit(x_treino, np.array(y_treino))
    y_teste = np.array([a.rotulo for a in teste])  # fresco × não fresco: o que o portão compara
    estados = _estados_previstos(modelo, x_teste)
    previsto = _nao_fresco(estados) if tres else modelo.predict(x_teste)

    saida_modelo = Path(saida_modelo)
    saida_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, saida_modelo)

    arquivos_teste = [a.arquivo for a in teste]
    relatorio = {
        "dataset": {
            "base": "AgriFreshNET (CC BY 4.0), manifesto do DVC",
            "divisao": f"por foto original, {_FRACAO_TESTE}% teste, só originais no teste",
            "total_originais": len({a.grupo for a in amostras}),
            "total_treino_augmentado": len(y_treino),
            "total_teste": len(teste),
            "n_correcoes": len(correcoes),
            "treinado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files_hash": hashlib.sha256("\n".join(a.chave for a in usados).encode()).hexdigest()[:16],
            "test_files": arquivos_teste,
        },
        "classes": ["fresco", "passando", "estragado"] if tres else ["fresco", "estragado"],
        "selecao": {"pesos": f"fresco 1, demais {peso:g}" if tres else "fresco 1, estragado 2", **selecao},
        "modelos": {"v2_classificador_treinado": {
            "descricao": "CLIP (512D) + regressão logística", **_metricas(y_teste, previsto),
            "matriz_confusao": confusion_matrix(y_teste, previsto, labels=[0, 1]).tolist(),
        }},
        "por_estagio": {
            e: {"n": int(sum(a.estagio == e for a in teste)),
                **_fracoes([s for a, s in zip(teste, estados) if a.estagio == e])}
            for e in sorted({a.estagio for a in teste if a.estagio})
        },
    }
    if tres:
        treinado = relatorio["modelos"]["v2_classificador_treinado"]
        treinado["descricao"] += " (3 classes)"
        treinado["f1_macro_3_estados"] = _f1_tres_estados(teste, estados)
        treinado["matriz_3_estados"] = {e: {k: v for k, v in d.items() if k != "n"}
                                        for e, d in relatorio["por_estagio"].items()}
    if linha_de_base == _PADRAO:
        linha_de_base = _linha_de_base_clip
    if linha_de_base is not None:
        zero = np.array(linha_de_base(extrator, [base / a for a in arquivos_teste]))
        relatorio["modelos"]["v1_clip_zero_shot"] = {"descricao": "CLIP sem treino", **_metricas(y_teste, zero)}

    # Teste de fora do domínio: amostras de outra fonte, que não entram neste treino (origem não registrada).
    fora = []
    for rotulo, pasta in ((0, "fresco"), (1, "estragado")):
        raiz = Path(pasta_amostras) / pasta if pasta_amostras else None
        if raiz and raiz.is_dir():
            fora += [(p, rotulo) for p in sorted(raiz.rglob("*"))
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".jfif", ".webp"}]
    if fora:
        x = _embeddings([p for p, _ in fora], [hashlib.sha256(p.read_bytes()).hexdigest() for p, _ in fora],
                        extrator, cache)
        y = np.array([r for _, r in fora])
        relatorio["fora_do_dominio"] = {
            "descricao": "amostras externas de data/freshness_samples (origem não registrada)", "n": len(fora),
            **_metricas(y, _nao_fresco(_estados_previstos(modelo, x)) if tres else modelo.predict(x)),
            "frescas_vistas_como": _fracoes(_estados_previstos(modelo, x[y == 0])),
        }

    saida_relatorio = Path(saida_relatorio)
    saida_relatorio.parent.mkdir(parents=True, exist_ok=True)
    saida_relatorio.write_text(json.dumps(relatorio, indent=1, ensure_ascii=False), encoding="utf-8")
    return relatorio


def caminhos_padrao() -> dict[str, Path]:
    raiz = config.root()
    return {
        "base": raiz / "datasets" / "freshness" / "organized",
        "saida_modelo": raiz / "models" / "frescor" / "classificador.joblib",
        "saida_relatorio": config.reports_dir() / "frescor_eval.json",
        "pasta_correcoes": raiz / "data" / "feedback" / "frescor",
        "pasta_amostras": raiz / "data" / "freshness_samples",
        "cache": raiz / "data" / "cache" / "frescor_embeddings.npz",
    }
