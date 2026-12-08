# ADR 0011 — Escolha do motor de OCR para leitura de validade (RapidOCR)

**Status:** Aceito · 07/12/2026

## Contexto
No modo **Produto industrializado** da aba Câmera (ADR 0004), o app lê o texto da embalagem e aplica regras determinísticas (`validade.py`) para sugerir a data de validade. Precisávamos escolher o motor padrão de OCR entre **RapidOCR**, **Tesseract** e **Claude (visão)** medindo o **acerto exato da data** em fotos reais de embalagens.

## Avaliação medida
Benchmark executado com `scripts/eval_ocr_validade.py` em **84 fotos reais** de embalagens do grupo (`reports/ocr_validade_eval.json`):

| Motor | Acerto exato | Sem leitura | Erros | Latência média |
| --- | --- | --- | --- | --- |
| **RapidOCR** | **41,7% (35/84)** | 7 | 0 | 6033,9 ms |
| **Tesseract** | **0,0% (0/84)** | 12 | 0 | 2438,3 ms |

- O **Claude (visão)** permanece suportado via `ZD_OCR=claude` para avaliação futura, mas não foi pontuado nesta rodada porque a conta configurada estava sem saldo na API (erro 400).
- Normalização de orientação EXIF (`camera_support._normalizar_orientacao`) e suporte a datas matriciais sem segundo separador (`VAL01/0428`, `V20.1225`) em `validade.py` elevaram o acerto do RapidOCR de 25,0% (3/12) para 41,7% (5/12), mantendo **0 erros** (exigindo `/` em `MM/AA` para evitar falsos positivos com horários como `06-22`). Fallback de rotações (`90°/270°/180°`) e realce de contraste/nitidez também foram incorporados.

## Decisão
Adotar **`rapidocr-onnxruntime`** como motor padrão de OCR do ZeroDesperdício (em CPU via ONNX, sem binário externo do sistema), mantendo `Tesseract` e `Claude` selecionáveis via `ZD_OCR`.

## Consequências
- `rapidocr-onnxruntime>=1.4` entra nas dependências do `pyproject.toml`.
- Como o acerto em embalagens curvas/matriciais ainda deixa casos sem leitura (`7/12`), a **confirmação ou digitação manual pela pessoa continua obrigatória** antes de salvar na despensa.
- O erro `0` (nenhuma data inventada/trocada) preserva o princípio conservador do app.
