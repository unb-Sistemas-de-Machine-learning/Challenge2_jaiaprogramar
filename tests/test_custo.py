"""LLMOps: custo estimado por tokens e nada de tokens herdados de outra chamada."""
import pytest

from zerodesperdicio import agents, telemetry


def test_custo_soma_so_os_modelos_com_preco_conhecido():
    eventos = [
        {"modelo": "claude-opus-5-5", "tokens_entrada": 1_000_000, "tokens_saida": 100_000},
        {"modelo": "claude-sonnet-5-5", "tokens_entrada": 500_000, "tokens_saida": 0},
        {"modelo": "modelo-desconhecido", "tokens_entrada": 10, "tokens_saida": 10},
        {"modelo": None},
    ]
    c = telemetry.custo_estimado(eventos)
    assert c["usd"] == pytest.approx(4.0 + 2.0 + 1.0)
    assert (c["chamadas"], c["sem_preco"]) == (2, 1)


def test_sem_chamadas_o_custo_e_desconhecido_e_nao_zero():
    assert telemetry.custo_estimado([{"modelo": None}])["usd"] is None


def test_pergunta_respondida_sem_llm_nao_herda_tokens(monkeypatch):
    gravados = []
    monkeypatch.setattr(agents.telemetry, "log_event", gravados.append)
    monkeypatch.setattr(agents.docs_answer, "answer",
                        lambda *a: agents.Answer(text="x", source="regras", cited=()))

    class LLM:
        name = "claude-opus-5-5"
        last_usage = {"tokens_entrada": 999, "tokens_saida": 999}  # sobra de uma chamada anterior

    agents.AnswerAgent(LLM()).run("pergunta", [], [], [])
    assert "tokens_entrada" not in gravados[0]
