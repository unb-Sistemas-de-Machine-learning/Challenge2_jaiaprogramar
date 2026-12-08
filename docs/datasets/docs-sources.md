# Fonte e licença — PDFs da Base 2 (Guia Alimentar e cartilhas)

Todas as obras são do Ministério da Saúde, publicadas na Biblioteca Virtual em Saúde (BVS/MS) sob
**CC BY-NC-SA 4.0** — https://creativecommons.org/licenses/by-nc-sa/4.0/deed.pt
(uso acadêmico, sem fins comerciais, citando a fonte e compartilhando adaptações pela mesma licença).

| `doc_id` | Obra | Ano | URL | Arquivo local |
|---|---|---|---|---|
| `guia_alimentar` | Guia alimentar para a população brasileira (2ª ed.) | 2014 | https://bvsms.saude.gov.br/bvs/publicacoes/guia_alimentar_populacao_brasileira_2ed.pdf | `data/raw/docs/guia_alimentar_2ed.pdf` |
| `cozinha_flv` | Na cozinha com as frutas, legumes e verduras | 2016 | https://bvsms.saude.gov.br/bvs/publicacoes/cozinha_frutas_legumes_verduras.pdf | `data/raw/docs/cozinha_flv.pdf` |
| `alimentos_regionais` | Alimentos regionais brasileiros (2ª ed.) | 2015 | https://bvsms.saude.gov.br/bvs/publicacoes/alimentos_regionais_brasileiros_2ed.pdf | `data/raw/docs/alimentos_regionais_2ed.pdf` |

## Como o registro é gerado

`make docs-fetch` baixa os PDFs e `make docs-build` gera `data/processed/docs_manifest.json`, com, para cada obra:
fonte (`url`), licença (`license`, `license_url`), **data de download** (`downloaded_at`), `pdf_sha256`,
páginas com texto e número de trechos. A página citada é a página **impressa** (`page_offset` no código).

## Registro desta aquisição

- **Download feito por / data:** Eduardo F., 08/12/2026
- **SHA-256 dos PDFs:**
  - `guia_alimentar_2ed.pdf`: `c9abefded671cafe914193c04f808df25dfaa315e5e744e477163fe24407f139`
  - `cozinha_flv.pdf`: `4b0039f939e096b2e0eb6d077ed5e77819d8c988bee697ecf4ee37d104c853b4`
  - `alimentos_regionais_2ed.pdf`: `152582093c5696cb0ffb895bf164d400da764ded8f06659bdb9f153498017b3f`
- **Resultado do build:** 758 páginas, 1.425 trechos (Guia Alimentar 347, Na Cozinha com FLV 204, Alimentos Regionais 874).
- **Revisão do Pedro:** pendente
