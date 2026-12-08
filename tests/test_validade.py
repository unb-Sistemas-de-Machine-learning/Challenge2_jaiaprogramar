from datetime import date

from zerodesperdicio.validade import FABRICACAO, VALIDADE, escolher_validade, extrair_datas


def test_separa_validade_de_fabricacao_e_lote():
    texto = "FAB: 10/01/2026\nVAL: 10/07/2026\nLOTE: L150126"
    r = escolher_validade(texto)
    assert r.sugerida == date(2026, 7, 10)
    assert r.confianca == "alta"
    tipos = {c.tipo: c.valor for c in r.candidatas}
    assert tipos[FABRICACAO] == date(2026, 1, 10)


def test_na_mesma_linha():
    r = escolher_validade("FAB 05/03/26 VAL 05/09/26 L 123")
    assert r.sugerida == date(2026, 9, 5)
    assert {c.tipo for c in r.candidatas} == {FABRICACAO, VALIDADE}


def test_palavra_chave_na_linha_anterior():
    r = escolher_validade("VALIDADE\n12/12/2026")
    assert r.sugerida == date(2026, 12, 12)
    assert r.confianca == "alta"


def test_so_mes_e_ano_vale_ate_o_fim_do_mes():
    r = escolher_validade("Consumir preferencialmente até 02/2028")
    assert r.sugerida == date(2028, 2, 29)
    assert r.candidatas[0].so_mes_ano


def test_mes_por_extenso_abreviado():
    r = escolher_validade("VAL 15 MAR 2027\nFAB 15 SET 2026")
    assert r.sugerida == date(2027, 3, 15)
    r2 = escolher_validade("VENC: 20/ABR/27")
    assert r2.sugerida == date(2027, 4, 20)


def test_duas_validades_sugere_a_mais_proxima_com_confianca_media():
    r = escolher_validade("VAL 10/10/2027\nVAL 10/04/2027")
    assert r.sugerida == date(2027, 4, 10)
    assert r.confianca == "media"


def test_sem_rotulo_usa_a_data_posterior_com_confianca_baixa():
    r = escolher_validade("FAB 01/02/2026\n01/08/2026")
    assert r.sugerida == date(2026, 8, 1)
    assert r.confianca == "baixa"


def test_data_sem_rotulo_nao_vira_validade_se_for_anterior_a_fabricacao():
    r = escolher_validade("FAB 01/08/2026\n01/02/2026")
    assert r.sugerida is None
    assert r.confianca == "nenhuma"


def test_lote_numerico_nao_vira_data():
    r = escolher_validade("LOTE 150126\nVAL 01/01/2027")
    assert [c.tipo for c in r.candidatas] == [VALIDADE]


def test_ocr_sem_segundo_separador_e_val_colado():
    r1 = escolher_validade("VALIDADE/LOTE:\nVAL01/0428")
    assert r1.sugerida == date(2028, 4, 1)
    assert r1.confianca == "alta"

    r2 = escolher_validade("Validade / Lote\nV20.1225\nLA240620")
    assert r2.sugerida == date(2025, 12, 20)
    assert r2.confianca == "alta"


def test_horario_lido_com_hifen_nao_vira_mes_ano():
    r = escolher_validade("06-22\nL2\n60/50")
    assert r.sugerida is None
    assert r.confianca == "nenhuma"


def test_data_impossivel_e_ignorada():
    assert extrair_datas("VAL 31/02/2027") == []
    assert extrair_datas("VAL 13/13/2027") == []


def test_texto_vazio_ou_sem_data():
    for t in ("", "Biscoito recheado 140 g\nIndústria brasileira"):
        r = escolher_validade(t)
        assert r.sugerida is None and r.confianca == "nenhuma"


def test_acento_e_minusculas():
    r = escolher_validade("Válido até: 03/05/2027")
    assert r.sugerida == date(2027, 5, 3)


def test_data_completa_nao_e_lida_tambem_como_mes_ano():
    cands = extrair_datas("VAL 10/07/2026")
    assert len(cands) == 1 and cands[0].valor == date(2026, 7, 10)


def test_cabecalho_fab_val_junto_segue_a_ordem_das_datas():
    for texto in ("FAB/VAL: 01/01/26 01/01/27", "FAB: VAL:\n01/01/2026 01/01/2027", "VAL/FAB 01/01/27 01/01/26"):
        r = escolher_validade(texto)
        assert r.sugerida == date(2027, 1, 1), texto
        assert {c.tipo for c in r.candidatas} == {FABRICACAO, VALIDADE}, texto


def test_cabecalho_fab_val_com_uma_data_so_nao_tem_confianca_alta():
    r = escolher_validade("FAB/VAL 01/01/26")
    assert r.confianca != "alta"


def test_palavras_parecidas_com_mes_nao_viram_data():
    for texto in ("CONTEM MAIS 30% DE FIBRAS", "NOVO 25% MAIOR", "SETOR 12", "MARCA 20", "BISCOITO OUTROS 27"):
        assert extrair_datas(texto) == [], texto


def test_mes_escrito_por_inteiro_continua_valendo():
    assert escolher_validade("VAL 15 MARCO 2027").sugerida == date(2027, 3, 15)
    assert escolher_validade("VAL MAIO/2027").sugerida == date(2027, 5, 31)
    assert escolher_validade("VAL 10DEZ26").sugerida == date(2026, 12, 10)


def test_mes_ano_com_ponto_ou_hifen_quando_ha_rotulo_de_validade():
    assert escolher_validade("VAL 06.27").sugerida == date(2027, 6, 30)
    assert escolher_validade("VAL 06-27").sugerida == date(2027, 6, 30)
    assert escolher_validade("VAL: 12.26").sugerida == date(2026, 12, 31)
    assert escolher_validade("VENC 03-28").sugerida == date(2028, 3, 31)


def test_numeros_de_embalagem_sem_rotulo_nao_viram_data_sem_segundo_separador():
    for texto in ("R$ 5.1226", "REG 10.0327", "SAC 11.0227", "CONT. 1.0527 L"):
        r = escolher_validade(texto)
        assert r.sugerida is None, texto
        assert r.confianca == "nenhuma", texto
