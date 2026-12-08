# Avaliação de OCR para leitura de validade

Coloque as fotos de embalagens em `data/validade_eval/imagens/` e crie `data/validade_eval/gabarito.json` (use `gabarito.example.json` como modelo).

Para rodar o benchmark comparando `rapidocr`, `tesseract` e `claude`:

```powershell
.\.venv\Scripts\python.exe scripts\eval_ocr_validade.py
```

O relatório completo é salvo em `reports/ocr_validade_eval.json`.
