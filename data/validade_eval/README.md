# Avaliação de OCR para leitura de validade

## Origem e licença das 12 imagens

- **Autor / origem:** fotos próprias tiradas por **Vitor** (integrante do grupo), em dezembro de 2026, de 84 embalagens reais de produtos domésticos (`01_macarrao.jpeg` a `84_margarina.jpeg`).
- **Uso e autorização:** autorizadas pelo autor para avaliação técnica e uso acadêmico no projeto ZeroDesperdício (sem dados pessoais ou rótulos identificáveis de terceiros).
- **Versionamento:** por opção de repositório, as imagens em `data/validade_eval/imagens/`, o `gabarito.json` e o `reports/ocr_validade_eval.json` ficam fora do Git.

## Como reproduzir

Coloque as fotos de embalagens em `data/validade_eval/imagens/` e crie `data/validade_eval/gabarito.json` (use `gabarito.example.json` como modelo).

Para rodar o benchmark comparando `rapidocr`, `tesseract` e `claude`:

```powershell
.\.venv\Scripts\python.exe scripts\eval_ocr_validade.py
```

O relatório completo é salvo em `reports/ocr_validade_eval.json`.
