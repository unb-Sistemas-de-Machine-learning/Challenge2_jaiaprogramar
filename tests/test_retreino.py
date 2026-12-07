"""Retreino do zd-frescor: divisão sem vazamento, relatório no formato do registro."""
import csv

import numpy as np
from PIL import Image

from zerodesperdicio.mlops import frescor, retreino


def _base(tmp_path, n=80):
    """Mini-base: cada foto original tem 2 cópias aumentadas; vermelho = estragado."""
    linhas = []
    for i in range(n):
        estragado = i % 2
        pasta = "produto_estragado" if estragado else "produto_fresco"
        estagio = "Rotten" if estragado else "Fresh"
        for prefixo in ("", "aug_1_", "aug_2_"):
            rel = f"{pasta}/p/{prefixo}{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            cor = (200, i, 0) if estragado else (0, 200, i)  # noqa
            Image.new("RGB", (8, 8), cor).save(tmp_path / rel)
            linhas.append({"image_path": rel, "source_path": f"Processed Data/{estagio} Tomate/{prefixo}IMG{i}.png",
                           "label": pasta, "status": "accepted", "sha256": f"h{i}{prefixo}"})
    linhas.append({**linhas[0], "status": "duplicate"})
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return tmp_path


class CorMedia:
    """Extrator falso: o 'embedding' é a cor média."""

    def extract_image_embedding(self, imagem):
        return np.asarray(Image.open(imagem).convert("RGB"), dtype=float).mean(axis=(0, 1)) / 255


def test_copias_aumentadas_da_mesma_foto_tem_o_mesmo_grupo():
    a = retreino.grupo_da_foto("Processed Data/Fresh Banana/IMG_1.jpg")
    b = retreino.grupo_da_foto("Processed Data/Fresh Banana/aug_144_IMG_1.jpg")
    assert a == b != retreino.grupo_da_foto("Processed Data/Fresh Banana/IMG_2.jpg")


def test_divisao_nao_vaza_foto_entre_treino_e_teste_e_teste_so_tem_originais(tmp_path):
    amostras = retreino.ler_manifesto(_base(tmp_path))
    assert len(amostras) == 240  # a duplicata fica de fora
    treino, teste = retreino.dividir(amostras)
    assert treino and teste
    assert not {a.grupo for a in treino} & {a.grupo for a in teste}
    assert not any(a.aumentada for a in teste)
    assert retreino.dividir(list(reversed(amostras)))[1] == teste  # não depende da ordem


def test_treino_gera_relatorio_que_o_registro_aceita(tmp_path):
    base = _base(tmp_path / "base")
    rel = retreino.treinar(base, tmp_path / "m.joblib", tmp_path / "r.json", extrator=CorMedia(),
                           linha_de_base=None)
    assert (tmp_path / "m.joblib").is_file() and (tmp_path / "r.json").is_file()
    m = frescor.metrics_from_report(rel)
    assert m["f1_macro"] > 0.9 and m["recall_estragado"] > 0.9
    assert frescor.eval_set_id(rel).startswith("fotos_teste:n=")
    assert set(rel["por_estagio"]) == {"fresh", "rotten"}


def test_correcoes_entram_so_no_treino(tmp_path):
    base = _base(tmp_path / "base")
    foto = tmp_path / "fb" / "a.png"
    foto.parent.mkdir()
    Image.new("RGB", (8, 8), (200, 0, 0)).save(foto)
    (tmp_path / "fb" / "correcoes.jsonl").write_text(
        '{"imagem": "a.png", "rotulo_certo": "estragado", "acertou": false}\nlixo\n'
        '{"imagem": "sumiu.png", "rotulo_certo": "fresco", "acertou": false}\n', encoding="utf-8")
    rel = retreino.treinar(base, tmp_path / "m.joblib", tmp_path / "r.json", extrator=CorMedia(),
                           linha_de_base=None, pasta_correcoes=tmp_path / "fb")
    assert rel["dataset"]["n_correcoes"] == 1
    assert not any("a.png" in f for f in rel["dataset"]["test_files"])


def test_regularizacao_e_escolhida_so_com_fotos_do_treino(tmp_path):
    base = _base(tmp_path / "base")
    rel = retreino.treinar(base, tmp_path / "m.joblib", tmp_path / "r.json", extrator=CorMedia(),
                           linha_de_base=None)
    s = rel["selecao"]
    assert s["C"] in retreino.GRADE_C and len(s["validacao"]) == len(retreino.GRADE_C)
    assert s["n_validacao"] > 0 and s["n_validacao"] < rel["dataset"]["total_treino_augmentado"]


def test_a_escolha_exige_recall_minimo_de_estragado():
    linhas = [{"C": 1, "f1_macro": 0.80, "recall_estragado": 0.97},
              {"C": 10, "f1_macro": 0.90, "recall_estragado": 0.70},
              {"C": 30, "f1_macro": 0.86, "recall_estragado": 0.93}]
    assert retreino.escolher_c(linhas) == 30
    assert retreino.escolher_c([{"C": 1, "f1_macro": 0.5, "recall_estragado": 0.5}]) == 1
