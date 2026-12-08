"""Ligação do zd-frescor ao registro: o treino de visão vira candidata, com o modelo treinado.

Lê o relatório que `zerodesperdicio.vision.train_classifier` grava (`reports/vision_eval.json`)
e o modelo (`models/freshness_classifier.joblib`). Não importa o código de visão: basta o
formato do relatório. A promoção passa pelo portão de `mlops/gates.yaml` (f1_macro e
recall_estragado ≥ 0,85, tolerância 0,01 contra a produção).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from zerodesperdicio.mlops import registry

MODEL = "zd-frescor"
_REPORT = "vision_eval.json"
_TRAINED = "v2_classificador_treinado"
_BASELINE = "v1_clip_zero_shot"
_METRICS = ("acuracia", "f1_macro", "f1_fresco", "f1_estragado", "recall_estragado")


@dataclass(frozen=True)
class ModeloFrescor:
    caminho: Path | None   # None: o app usa o modelo do repositório
    versao: int | None
    treinado_em: str | None
    aviso: str | None


def modelo_de_producao(*, model: str | None = None) -> ModeloFrescor:
    """Classificador da versão marcada como produção. Nunca levanta: sem registro, o app segue."""
    padrao = "usando o modelo do repositório (treino inicial, poucas fotos)."
    try:
        v = registry.production(model or MODEL)
        if v is None:
            return ModeloFrescor(None, None, None, f"Sem versão de frescor em produção: {padrao}")
        nome = v.params.get("arquivo_modelo_3classes") or v.params.get("arquivo_modelo")
        caminho = registry.artifact_file(v, nome or "freshness_classifier.joblib")
        if not caminho.is_file():
            raise FileNotFoundError(caminho)
    except Exception:  # registro fora do ar, artefato apagado etc.
        return ModeloFrescor(None, None, None, f"Não consegui ler a versão em produção: {padrao}")
    return ModeloFrescor(caminho, v.version, v.params.get("treinado_em") or None, None)


def metrics_from_report(report: dict) -> dict[str, float]:
    """Métricas do classificador treinado no conjunto de teste, mais a linha de base zero-shot."""
    trained = report["modelos"][_TRAINED]
    missing = [k for k in _METRICS if k not in trained]
    if missing:
        raise ValueError(f"Relatório sem as métricas {', '.join(missing)}: rode o treino de novo "
                         "(versão que calcula recall_estragado e separa treino e teste por foto).")
    metrics = {k: float(trained[k]) for k in _METRICS}
    if "f1_macro_3_estados" in trained:
        metrics["f1_macro_3_estados"] = float(trained["f1_macro_3_estados"])
    baseline = report["modelos"].get(_BASELINE, {})
    if "f1_macro" in baseline:
        metrics["baseline_f1_macro"] = float(baseline["f1_macro"])
        metrics["ganho_f1_macro"] = metrics["f1_macro"] - metrics["baseline_f1_macro"]
    return metrics


def eval_set_id(report: dict) -> str:
    """Identifica o conjunto de teste pelas fotos que o compõem (a ordem da lista não importa)."""
    files = report.get("dataset", {}).get("test_files")
    if not files:
        raise ValueError("Relatório sem a lista test_files: não dá para saber em que fotos o modelo foi testado.")
    digest = hashlib.sha256("\n".join(sorted(files)).encode("utf-8")).hexdigest()[:12]
    return f"fotos_teste:n={len(files)}:arquivos={digest}"


def register_candidate(report_path: Path, model_path: Path, *, model: str | None = None) -> registry.Version:
    report_path, model_path = Path(report_path), Path(model_path)
    if not report_path.is_file():
        raise registry.RegistryError(f"O relatório {report_path} não existe: rode o treino de visão antes.")
    if not model_path.is_file():
        raise registry.RegistryError(f"O modelo {model_path} não existe: rode o treino de visão antes.")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = metrics_from_report(report)
        eval_set = eval_set_id(report)
    except (ValueError, KeyError, TypeError) as e:
        raise registry.RegistryError(f"Relatório de visão inválido ({report_path}): {e}") from e
    ds = report.get("dataset", {})
    params = {
        "modelo": "LogisticRegression sobre embeddings CLIP",
        "backbone": "Qdrant/clip-ViT-B-32-vision (ONNX)",
        "n_originais": str(ds.get("total_originais", "")),
        "n_treino_augmentado": str(ds.get("total_treino_augmentado", "")),
        "n_teste": str(ds.get("total_teste", "")),
        "files_hash": str(ds.get("files_hash", "")),
        "modelo_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "treinado_em": str(ds.get("treinado_em", "")),
    }
    if len(report.get("classes", [])) == 3:
        # Nome de parâmetro diferente de propósito: o código antigo não acha o arquivo e usa o modelo do
        # repositório, em vez de ler um modelo de 3 classes como se fosse de 2 (mostraria podre como fresco).
        params |= {"formato_modelo": "3classes", "arquivo_modelo_3classes": model_path.name}
    else:
        params["arquivo_modelo"] = model_path.name
    return registry.log_candidate(
        model or MODEL, params=params, metrics=metrics, artifacts={_REPORT: report},
        eval_set=eval_set, files=[model_path],
    )
