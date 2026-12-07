# Versões congeladas para a entrega (07/12/2026)

Registro local (MLflow) da máquina de MLOps. Log completo de promoções: `reports/promocoes.jsonl` (local).

| Modelo | Versão | Métricas do portão | Conjunto de avaliação | Commit |
|---|---|---|---|---|
| `zd-rag-receitas` | v1 | recall@10 0,810 · MRR 0,489 | 300 receitas "known item", semente 42 | `d23114f` |
| `zd-frescor` | v2 | F1 macro 0,888 · recall de estragado 0,953 | 1.051 fotos originais (`bf8e4bac8cbc`) | `f35ee1d` |
| `zd-explicacao` | nenhuma | — | 30 despensas fixas (falta chave de API) | — |

- **RAG:** `paraphrase-multilingual-MiniLM-L12-v2`; pesos 0,5 cobertura, 0,4 urgência, 0,1 semântica (com preferência: 0,4 / 0,3 / 0,3); 40 candidatas por fonte; base `97dd647b4410…`.
- **Frescor:** CLIP ViT-B/32 (ONNX) + regressão logística, C=300, estragado com peso 2; modelo `babae5426604…`.
- **Explicação:** prompt `explicacao-v1` (hash `1bdecada982c`), LLM padrão `claude-opus-5-5`.

## Reproduzir em outra máquina

```bash
make setup
.venv/bin/dvc pull datasets/freshness/organized.dvc   # base de frescor (ver README)
make fetch build index eval                            # receitas e candidata do RAG
make promote MODEL=zd-rag-receitas VERSION=1
make retrain                                           # treina, registra e passa pelo portão
make status
```

O número da versão depende do histórico de cada registro. As métricas do frescor devem ser as mesmas
(testado com `dvc repro -f -s treinar_frescor` na mesma máquina). As receitas são baixadas do
Wikilivros, que muda com o tempo.
