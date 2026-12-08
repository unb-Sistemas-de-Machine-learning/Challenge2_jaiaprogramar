"""Frescor com 3 classes (fresco, passando, estragado): estados da tela, retreino e compatibilidade."""
import csv
import json
from datetime import date

import numpy as np
import pytest
from PIL import Image

from zerodesperdicio import feedback
from zerodesperdicio.mlops import frescor, registry, retreino
from zerodesperdicio.vision.agent import VisionAgent
from zerodesperdicio.vision.train_classifier import FreshnessClassifierService, decidir_estado


@pytest.mark.parametrize("probs,estado", [
    ([0.9, 0.08, 0.02], "fresco"),
    ([0.4, 0.35, 0.25], "consumir_urgente"),      # fresco é o maior, mas 60% de não estar: não diz fresco
    ([0.1, 0.7, 0.2], "consumir_urgente"),        # passando não é impróprio
    ([0.05, 0.1, 0.85], "improprio_para_consumo"),
    ([0.51, 0.0, 0.49], "fresco"),
    ([0.5, 0.0, 0.5], "improprio_para_consumo"),
])
def test_estado_com_tres_classes(probs, estado):
    assert decidir_estado(probs, [0, 1, 2]) == estado


def test_modelo_de_duas_classes_continua_com_os_limiares_antigos():
    assert decidir_estado([0.6, 0.4], [0, 1]) == "fresco"
    assert decidir_estado([0.4, 0.6], [0, 1]) == "consumir_urgente"
    assert decidir_estado([0.2, 0.8], [0, 1]) == "improprio_para_consumo"


def test_classes_desconhecidas_sao_recusadas():
    with pytest.raises(ValueError):
        decidir_estado([0.5, 0.5], ["a", "b"])


class _Modelo:
    classes_ = np.array([0, 1, 2])

    def __init__(self, probs):
        self.probs = probs

    def predict_proba(self, x):
        return np.array([self.probs])


class _Clip:
    def extract_image_embedding(self, img):
        return np.zeros(4)


def _agente(probs):
    s = FreshnessClassifierService(clip_extractor=_Clip())
    s._model = _Modelo(probs)
    return VisionAgent(s)


def test_passando_entra_na_despensa_com_prioridade():
    r = _agente([0.1, 0.8, 0.1]).analyze_image(Image.new("RGB", (4, 4)), "banana", date(2026, 12, 8))
    assert (r.status, r.apto_para_consumo, r.sobe_prioridade) == ("consumir_urgente", True, True)
    assert not r.precisa_revisao_humana and r.confianca == pytest.approx(0.8)
    assert "Atenção" in r.alerta and "amanhã" in r.alerta


def test_duvida_pede_confirmacao_e_alertas_tem_acento():
    r = _agente([0.3, 0.3, 0.4]).analyze_image(Image.new("RGB", (4, 4)), "banana")
    assert r.status == "improprio_para_consumo" and r.precisa_revisao_humana
    assert "NÃO CONSUMIR" in r.alerta and "deterioração" in r.alerta
    fresco = _agente([0.97, 0.02, 0.01]).analyze_image(Image.new("RGB", (4, 4)), "banana")
    assert "não garante segurança" in fresco.alerta


# ------------------------------------------------------------ retreino

def _base(tmp_path, n=120):
    """Vermelho = estragado, amarelo = passando, verde = fresco."""
    cores = {0: (20, 200, 20), 1: (200, 200, 20), 2: (200, 20, 20)}
    estagios = {0: "Fresh", 1: "Semi Fresh", 2: "Rotten"}
    linhas = []
    for i in range(n):
        c = i % 3
        pasta = "produto_fresco" if c == 0 else "produto_estragado"
        for prefixo in ("", "aug_1_"):
            rel = f"{pasta}/p/{prefixo}{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            r, g, b = cores[c]
            Image.new("RGB", (8, 8), (r, g, b + i % 40)).save(tmp_path / rel)
            linhas.append({"image_path": rel, "source_path": f"Processed Data/{estagios[c]} Tomate/{prefixo}IMG{i}.png",
                           "label": pasta, "status": "accepted", "sha256": f"h{i}{prefixo}"})
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return tmp_path


class _CorMedia:
    def extract_image_embedding(self, imagem):
        return np.asarray(Image.open(imagem).convert("RGB"), dtype=float).mean(axis=(0, 1)) / 255


def test_retreino_com_os_tres_estagios_gera_modelo_de_3_classes(tmp_path):
    rel = retreino.treinar(_base(tmp_path / "b"), tmp_path / "m.joblib", tmp_path / "r.json",
                           extrator=_CorMedia(), linha_de_base=None, tres_classes=True)
    import joblib
    assert list(joblib.load(tmp_path / "m.joblib").classes_) == [0, 1, 2]
    assert rel["classes"] == ["fresco", "passando", "estragado"]
    m = frescor.metrics_from_report(rel)   # o portão continua olhando fresco × não fresco
    assert m["f1_macro"] > 0.9 and m["recall_estragado"] > 0.9 and m["f1_macro_3_estados"] > 0.9
    assert set(rel["modelos"]["v2_classificador_treinado"]["matriz_3_estados"]) == {"fresh", "semi fresh", "rotten"}
    assert rel["selecao"]["recall_minimo"] > 0


def test_versao_de_3_classes_nao_e_carregada_pelo_codigo_antigo(registry_env, tmp_path):
    """Código antigo lê `arquivo_modelo`; um modelo de 3 classes não pode aparecer ali (leria podre como fresco)."""
    base = _base(tmp_path / "b")
    retreino.treinar(base, tmp_path / "m.joblib", tmp_path / "r.json", extrator=_CorMedia(), linha_de_base=None,
                     tres_classes=True)
    v = frescor.register_candidate(tmp_path / "r.json", tmp_path / "m.joblib", model=registry_env)
    assert "arquivo_modelo" not in v.params
    assert v.params["arquivo_modelo_3classes"] == "m.joblib" and v.params["formato_modelo"] == "3classes"
    from zerodesperdicio.mlops.gates import GateSpec
    registry.promote(registry_env, v.version, by="t", gates={registry_env: GateSpec({"f1_macro": 0.5}, {}, 0.1)})
    assert frescor.modelo_de_producao(model=registry_env).caminho.is_file()


def test_correcao_passando_vira_a_classe_do_meio(monkeypatch, tmp_path):
    import io

    monkeypatch.setenv("ZD_FEEDBACK_DIR", str(tmp_path))
    b = io.BytesIO()
    Image.new("RGB", (4, 4)).save(b, "PNG")
    feedback.registrar_correcao(b.getvalue(), "consumir_urgente", "semi")
    linha = json.loads((tmp_path / "correcoes.jsonl").read_text())
    assert linha["acertou"] is True
    assert [r for _, r in retreino.ler_correcoes(tmp_path)] == [1]
    feedback.registrar_correcao(b.getvalue(), "improprio_para_consumo", "semi")
    assert json.loads((tmp_path / "correcoes.jsonl").read_text().splitlines()[-1])["acertou"] is False


def test_o_padrao_continua_com_duas_classes(tmp_path):
    """3 classes é opção: sem pedir, a base com três estágios gera o modelo de 2 classes."""
    import joblib

    rel = retreino.treinar(_base(tmp_path / "b"), tmp_path / "m.joblib", tmp_path / "r.json",
                           extrator=_CorMedia(), linha_de_base=None)
    assert list(joblib.load(tmp_path / "m.joblib").classes_) == [0, 1]
    assert rel["classes"] == ["fresco", "estragado"]
    assert "matriz_3_estados" not in rel["modelos"]["v2_classificador_treinado"]


def test_pedir_3_classes_sem_os_tres_estagios_e_erro(tmp_path):
    base = _base(tmp_path / "b")
    linhas = [x for x in (base / "manifest.csv").read_text().splitlines() if "Semi Fresh" not in x]
    (base / "manifest.csv").write_text("\n".join(linhas) + "\n")
    with pytest.raises(ValueError, match="três estágios"):
        retreino.treinar(base, tmp_path / "m.joblib", tmp_path / "r.json", extrator=_CorMedia(),
                         linha_de_base=None, tres_classes=True)


@pytest.mark.parametrize("args,esperado", [([], False), (["--tres-classes"], True)])
def test_terminal_so_treina_3_classes_quando_pedido(monkeypatch, args, esperado):
    from zerodesperdicio.mlops.__main__ import main

    visto = {}

    def treinar(**kwargs):
        visto.update(kwargs)
        raise ValueError("para aqui")

    monkeypatch.setattr(retreino, "treinar", treinar)
    assert main(["retreinar", *args]) == 2
    assert visto["tres_classes"] is esperado


@pytest.mark.parametrize("extra,tem", [([], False), (["CLASSES=3"], True)])
def test_make_retrain_repassa_a_escolha(extra, tem):
    import os
    import subprocess

    from zerodesperdicio import config

    # Rodando por `make test`, o make de dentro herdaria o de fora e imprimiria "Entering directory".
    limpo = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS", "CLASSES")}
    saida = subprocess.run(["make", "--no-print-directory", "-n", "retrain", *extra], cwd=config._REPO_ROOT,
                           env=limpo, capture_output=True, text=True, timeout=60, check=True).stdout
    # o shell decide pela variável; o make -n mostra a expressão, e a variável vai pelo ambiente
    assert "--tres-classes" in saida
    echo = saida.replace(".venv/bin/python -I -m zerodesperdicio.mlops", "echo")
    env = {"CLASSES": "3"} if tem else {}
    rodado = subprocess.run(["sh", "-c", echo], env={"PATH": "/usr/bin:/bin", **env}, capture_output=True,
                            text=True, timeout=60, check=True).stdout
    assert ("--tres-classes" in rodado) is tem
