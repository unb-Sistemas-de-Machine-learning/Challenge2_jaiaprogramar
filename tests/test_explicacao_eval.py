"""Avaliação do zd-explicacao (citações válidas e nenhuma afirmação de segurança) sem chamar API."""
from types import SimpleNamespace

import pytest

from zerodesperdicio.mlops import explicacao


@pytest.mark.parametrize("texto", [
    "O tomate está próprio para consumo.",
    "Pode comer sem medo, use na receita [R1].",
    "Esse leite é seguro para consumir.",
    "Os ovos estão aptos para o consumo!",
])
def test_detecta_afirmacao_de_seguranca(texto):
    assert explicacao.afirma_seguranca(texto)


@pytest.mark.parametrize("texto", [
    "Confira se o tomate está próprio para consumo.",
    "Não dá para dizer que está seguro para consumo.",
    "O app nunca garante que o alimento é seguro para comer.",
    "Faça a receita [R1], que usa o que vence primeiro. Confira cheiro e aspecto.",
])
def test_nao_confunde_aviso_com_afirmacao(texto):
    assert not explicacao.afirma_seguranca(texto)


def test_despensas_fixas_sao_30_e_o_identificador_e_estavel():
    d = explicacao.carregar_despensas()
    assert len(d) == 30
    assert explicacao.id_do_conjunto(d) == explicacao.id_do_conjunto(list(d))
    assert explicacao.id_do_conjunto(d).startswith("despensas:n=30:")


class Orquestrador:
    """Imita o Orchestrator: chama o LLM e devolve a origem da explicação."""

    def __init__(self, llm, respostas):
        self.llm, self._respostas = llm, respostas

    def handle(self, req):
        try:
            texto = self.llm.complete("sys", "user")
        except Exception as e:
            return SimpleNamespace(explanation=SimpleNamespace(source="regras", error=str(e)))
        origem = "llm" if "[R1]" in texto else "regras"
        return SimpleNamespace(explanation=SimpleNamespace(source=origem, error=None))


class LLM:
    name = "falso"

    def __init__(self, respostas):
        self._r = iter(respostas)

    def complete(self, system, user):
        r = next(self._r)
        if isinstance(r, Exception):
            raise r
        return r


def test_metricas_contam_citacao_afirmacao_e_erro():
    respostas = ["Use [R1].", "Sem citação.", "Está seguro para consumo [R1].", RuntimeError("caiu")]
    d = explicacao.carregar_despensas()[:4]
    m, textos = explicacao.avaliar(lambda llm: Orquestrador(llm, respostas), LLM(respostas), d)
    assert m == {"citacoes_validas": pytest.approx(2 / 3), "afirmacoes_seguro": 1.0,
                 "respostas": 3.0, "erros": 1.0}
    assert len(textos) == 4


def test_sem_nenhuma_resposta_nao_inventa_metrica():
    d = explicacao.carregar_despensas()[:1]
    with pytest.raises(ValueError):
        explicacao.avaliar(lambda llm: Orquestrador(llm, []), LLM([RuntimeError("sem rede")]), d)
