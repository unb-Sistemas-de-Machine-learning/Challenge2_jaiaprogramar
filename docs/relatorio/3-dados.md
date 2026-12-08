# 3. Dados

*Rascunho para revisão de Eduardo.*

| Base | Origem e licença | Tamanho | Uso |
|---|---|---|---|
| Receitas | Wikilivros, "Livro de receitas", CC BY-SA 4.0 | 2.088 receitas | sugestões |
| Documentos | 3 publicações do Ministério da Saúde, CC BY-NC-SA 4.0 | 609 páginas com texto; 1.075 trechos indexados | conservação, com página |
| Frescor | AgriFreshNET v1 (Mendeley, CC BY 4.0, DOI 10.17632/42m5tb7yv9.1) | 14.120 imagens aceitas, 40 duplicadas; 8 produtos | treino do classificador |

**Pipeline.** Coleta, preparo, índice e avaliação encadeados no `dvc.yaml`; os dados ficam fora do git, num remote
no Google Drive. Cada receita guarda URL, revisão e licença; cada PDF, URL, licença e hash.

**Qualidade.** A extração das receitas foi conferida à mão (93 de 100). Na base de frescor, o manifesto registra
SHA-256, produto e situação de cada imagem.

**Um cuidado que mudou os resultados.** A base de frescor traz cópias aumentadas das mesmas fotos (8.929 das 14.120
imagens vêm de 5.206 fotos originais). Dividir treino e teste ao acaso colocaria cópias nos dois lados; a divisão
é feita por foto original.

> A completar: o mutirão de fotos rotuladas do grupo (não realizado até agora); a origem e a licença das 79 imagens
> de `data/freshness_samples/`, que não estão registradas; e a revisão de licença pendente em
> `docs/datasets/freshness-sources.md`.
