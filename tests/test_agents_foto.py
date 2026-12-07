"""Agente de Visão dentro do orquestrador."""
from datetime import date

from PIL import Image

from conftest import FakeEmbedder
from test_agents import RECIPES, FakeLLM
from test_vision import StubClassifierService
from zerodesperdicio.agents import Orchestrator
from zerodesperdicio.index import VectorIndex
from zerodesperdicio.vision.agent import VisionAgent


def test_orchestrator_analisar_foto_registra_rastro(tmp_path):
    vec = VectorIndex(tmp_path / "idx", FakeEmbedder())
    vec.build(RECIPES, "x")
    orch = Orchestrator(RECIPES, vec, FakeLLM(), vision=VisionAgent(StubClassifierService(0.60)))
    res, trace = orch.analisar_foto(Image.new("RGB", (16, 16)), "tomate", date(2026, 12, 5))
    assert res.sobe_prioridade
    assert [t.agent for t in trace] == ["Visão"]
