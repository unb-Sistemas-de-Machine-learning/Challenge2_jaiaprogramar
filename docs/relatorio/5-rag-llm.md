# 5. RAG e LLM

*Rascunho para revisão de Gabriel.*

**Duas bases e um roteador.** Receitas (Wikilivros) e documentos (Ministério da Saúde). O roteador, por regras,
decide onde buscar; alimento "se perdendo" vai para as duas (ADRs 0006, 0009 e 0010).

**Receitas.** Embeddings multilíngues no ChromaDB mais índice invertido de ingredientes; ranking determinístico.

| Busca | recall@10 | MRR |
|---|---|---|
| Só embeddings | 0,19 | 0,094 |
| Só ingredientes | 0,88 | 0,771 |
| Híbrida do app | 0,81 | 0,489 |
| Híbrida com preferência escrita | 0,76 | 0,447 |

O ranking do app perde para a busca por ingredientes nesse teste porque favorece o que a pessoa consegue fazer agora.

**Documentos (30 perguntas).** Página certa entre as 5 primeiras: 0,87 (MRR 0,744); só embeddings, 0,30. Roteador:
50 de 50. Respostas por regras: citações válidas 1,00; página citada correta 0,767.

**Guarda-corpos.** Resposta do LLM sem citação, com citação inexistente ou afirmando segurança é descartada e entra
a resposta por regras.

**Limites.** Pesos e sinônimos foram ajustados olhando os erros das mesmas 30 perguntas, então o número é otimista
(ADR 0009). A fidelidade das respostas do LLM não foi medida: faltou chave de API.
