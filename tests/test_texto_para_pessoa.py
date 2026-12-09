"""Os marcadores [D1]/[R1] servem para conferir citações; quem usa o app vê só a fonte e a página."""
from types import SimpleNamespace

from zerodesperdicio.app_support import sem_marcadores

TRECHOS = [SimpleNamespace(citation="Na Cozinha com FLV, p. 20"), SimpleNamespace(citation="Guia, p. 7")]


def test_marcador_seguido_da_fonte_some_sem_repetir_a_fonte():
    texto = "- Guarde na geladeira. [D1] (Na Cozinha com FLV, p. 20)"
    assert sem_marcadores(texto, TRECHOS) == "- Guarde na geladeira. (Na Cozinha com FLV, p. 20)"


def test_marcador_sozinho_vira_a_fonte_com_pagina():
    assert sem_marcadores("Lave antes de guardar [D2].", TRECHOS) == "Lave antes de guardar (Guia, p. 7)."


def test_marcador_de_receita_some():
    assert sem_marcadores("Faça Panqueca de banana [R1] hoje.") == "Faça Panqueca de banana hoje."
