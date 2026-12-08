from zerodesperdicio.docs_pipeline import (
    CHUNK_CHARS, SOURCES, SOURCES_BY_ID, Chunk, Page, boilerplate_lines, chunk_page, citation, clean_page,
    sections, split_text, _downloaded_at,
)

FOOD_PAGE = """Abacate
CARACTERÍSTICAS NUTRICIONAIS
É ótima fonte de gordura monoinsaturada.
COMO ARMAZENAR
O abacate maduro deve ser conservado na geladeira e dura de 4 a 7 dias.
Abacaxi
CARACTERÍSTICAS NUTRICIONAIS
É rico em vitaminas A, do complexo B e vitamina C.
COMO ARMAZENAR
Quando maduro, consuma o quanto antes. Mantenha na geladeira por 3 dias.
10
Ministério da Saúde
Na cozinha com as frutas, legumes e verduras"""


def test_boilerplate_only_at_page_edges():
    pages = [f"Cabeçalho do livro\ntexto {i} COMO ARMAZENAR\nRodapé {i}" for i in range(10)]
    bp = boilerplate_lines(pages)
    assert "cabeçalho do livro" in bp
    assert "rodapé" in bp  # o número da página não impede a repetição


def test_clean_page_removes_numbers_headers_ligatures_and_hyphenation():
    text = "MINISTÉRIO DA SAÚDE\n127126\nPre/f_ira frutas /f_irmes e evite apertá-\nlas na feira.\nfim"
    out = clean_page(text, {"ministério da saúde"})
    assert "MINISTÉRIO" not in out and "127126" not in out
    assert "Prefira frutas firmes" in out
    assert "apertálas" in out


def test_label_after_title_is_kept_even_if_repeated():
    bp = {"características nutricionais"}
    out = clean_page("Abacate\nCARACTERÍSTICAS NUTRICIONAIS\nÉ ótima fonte.", bp)
    assert "CARACTERÍSTICAS NUTRICIONAIS" in out


def test_sections_one_per_food():
    secs = sections(FOOD_PAGE)
    assert [h for h, _ in secs] == ["Abacate", "Abacaxi"]
    assert "4 a 7 dias" in secs[0][1] and "3 dias" in secs[1][1]


def test_sections_two_columns_titles_distributed_in_order():
    text = ("Beterraba\nCenoura\nCARACTERÍSTICAS NUTRICIONAIS\ntexto da beterraba.\n"
            "CARACTERÍSTICAS NUTRICIONAIS\ntexto da cenoura.")
    secs = sections(text)
    assert [h for h, _ in secs] == ["Beterraba", "Cenoura"]
    assert "cenoura." in secs[1][1] and "beterraba." not in secs[1][1]


def test_sections_without_pattern_is_whole_page():
    assert sections("Um parágrafo qualquer.\nOutro.") == [("", "Um parágrafo qualquer.\nOutro.")]


def test_split_text_respects_size_and_sentences():
    text = " ".join(f"Frase número {i} sobre conservar alimentos em casa." for i in range(60))
    pieces = split_text(text, size=300)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    assert all(p.endswith(".") for p in pieces)


def test_split_text_cuts_giant_sentence():
    pieces = split_text("palavra " * 400, size=200)
    assert all(len(p) <= 200 for p in pieces)


def test_chunk_page_ids_page_and_heading():
    chunks = chunk_page(Page("cozinha_flv", 10, 10, FOOD_PAGE))
    assert chunks and all(c.page == 10 and c.doc_id == "cozinha_flv" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.heading for c in chunks} == {"Abacate", "Abacaxi"}
    assert all(c.kind == "orientacao" for c in chunks)
    assert all(len(c.text) <= CHUNK_CHARS for c in chunks)


def test_recipe_page_is_marked():
    page = Page("cozinha_flv", 87, 87, "Tortinhas de Banana\nINGREDIENTES\n2 bananas\nMODO DE PREPARO\n"
                                      "Amasse as bananas e misture tudo muito bem antes de levar ao forno quente.")
    assert {c.kind for c in chunk_page(page)} == {"receita"}


def test_short_page_has_no_chunks():
    assert chunk_page(Page("guia_alimentar", 1, 2, "GUIA")) == []


def test_embedding_text_repeats_heading_for_continuation():
    c = Chunk("x", "cozinha_flv", 20, "Alface", "COMO ARMAZENAR envolva em papel-toalha úmido.")
    assert c.embedding_text().startswith("Alface. ")
    c0 = Chunk("y", "cozinha_flv", 20, "Alface", "Alface CARACTERÍSTICAS ...")
    assert c0.embedding_text() == c0.text


def test_citation_uses_short_name_and_printed_page():
    assert citation(Chunk("x", "guia_alimentar", 88, "", "t")) == "Guia Alimentar, p. 88"


def test_sources_are_consistent():
    assert len(SOURCES_BY_ID) == len(SOURCES)
    for s in SOURCES:
        assert s.url.startswith("https://") and s.file.endswith(".pdf")
        assert s.license == "CC BY-NC-SA 4.0"



def test_downloaded_at_uses_fetch_sidecar_and_defaults_to_unknown(tmp_path):
    import json

    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"pdf")
    assert _downloaded_at(pdf) == "desconhecida"
    (tmp_path / "test.pdf.json").write_text(
        json.dumps({"downloaded_at": "2026-12-08T16:00:00+00:00"}), encoding="utf-8"
    )
    assert _downloaded_at(pdf) == "2026-12-08T16:00:00+00:00"