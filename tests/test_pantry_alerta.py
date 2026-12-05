"""Campo `alerta` do PantryItem: persiste no JSON e arquivos antigos continuam válidos."""
from datetime import date

from zerodesperdicio.pantry import PantryItem, PantryState, PantryStore


def test_alerta_persiste_no_json(tmp_path):
    store = PantryStore(tmp_path / "p.json")
    store.save(PantryState([PantryItem("tomate", "1 un", date(2026, 12, 5), "foto: consumir urgente")]))
    state, warn = store.load()
    assert warn is None and state.items[0].alerta == "foto: consumir urgente"


def test_arquivo_antigo_sem_alerta_continua_valido(tmp_path):
    (tmp_path / "velho.json").write_text('{"items": [{"name": "ovo", "quantity": "", "expires_on": null}]}')
    state, warn = PantryStore(tmp_path / "velho.json").load()
    assert warn is None and state.items[0].alerta == ""
