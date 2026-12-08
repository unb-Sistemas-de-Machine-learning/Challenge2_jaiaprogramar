# ADR 0009 — Base de documentos: fontes, recorte por página e busca

**Status:** Proposto · 30/11/2026 · Gabriel

## Contexto
O ADR 0006 criou a Base 2 (Guia Alimentar e cartilhas) com citação de página. Faltava decidir quais documentos usar, como recortar e como buscar.

## Decisão
- **Fontes:** três obras publicadas pelo Ministério da Saúde sob CC BY-NC-SA 4.0 (uso acadêmico, sem fins comerciais, citando a fonte); a cartilha *Na cozinha com as frutas, legumes e verduras* credita também a Universidade Federal de Minas Gerais: *Guia alimentar para a população brasileira* (2ª ed., 2014), *Na cozinha com as frutas, legumes e verduras* (2016) e *Alimentos regionais brasileiros* (2ª ed., 2015). URL, licença e hash de cada PDF ficam em `data/processed/docs_manifest.json`.
- **Página citada = página impressa**, não a do PDF (deslocamento conferido no sumário de cada obra).
- **Trechos nunca atravessam páginas** (até 900 caracteres, cortados em fim de frase). Nas cartilhas, cada alimento vira uma seção com o nome como título.
- **Páginas de receita ficam fora do índice** (são marcadas `receita` nos trechos). Receitas são a Base 1; com elas dentro, perguntas de conservação traziam receitas no topo.
- **Busca híbrida ponderada:** BM25 (com expansão de sinônimos do usuário: "guardar" → "armazenar", "conservar") + embeddings + título do trecho, fundidos por RRF com pesos 1,0 / 0,5 / 1,0.

## Evidência (30 perguntas, `eval/docs_questions.jsonl`)
| Configuração (híbrida) | recall@1 | recall@5 | MRR |
|---|---|---|---|
| Linha de base: RRF 1:1, com receitas | 0,17 | 0,40 | 0,25 |
| Sem receitas + sinônimos + título + pesos | 0,67 | 0,87 | 0,74 |

Os embeddings sozinhos ficam em recall@5 = 0,30: o modelo multilíngue pequeno não distingue bem nomes de alimentos.

## Consequências
- Os sinônimos e pesos foram ajustados olhando os erros dessas 30 perguntas, então o número é otimista. É preciso um conjunto reservado (perguntas novas, escritas por outra pessoa) para a medida final.
- Trocar o modelo de embeddings ou os pesos exige reconstruir o índice e rodar `make docs-eval` de novo.