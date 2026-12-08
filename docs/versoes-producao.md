# Versões congeladas para a entrega

Registro local (MLflow) da máquina de MLOps. Log de promoções: `reports/promocoes.jsonl` (local).

| Modelo | Versão | Métricas do portão | Conjunto de avaliação | Commit |
|---|---|---|---|---|
| `zd-rag-receitas` | v4 | recall@10 0,810 · MRR 0,489 · com preferência 0,760 / 0,447 | 300 receitas "known item", base `97dd647b4410` | `890b703` |
| `zd-frescor` | v2 | F1 macro 0,888 · recall de estragado 0,953 | 1.051 fotos originais (`bf8e4bac8cbc`) | `f35ee1d` |
| `zd-rag-documentos` | v1 | página no top 5 0,867 · MRR 0,744 · roteador 1,00 · citações 1,00 · página citada 0,767 | 30 perguntas e 50 de roteamento | `890b703` |
| `zd-explicacao` | nenhuma | — | 30 despensas fixas (falta chave de API) | — |

- **Receitas:** `paraphrase-multilingual-MiniLM-L12-v2`; pesos 0,5 cobertura, 0,4 urgência, 0,1 semântica (com preferência 0,4 / 0,3 / 0,3); 40 candidatas por fonte.
- **Frescor:** CLIP ViT-B/32 (ONNX) + regressão logística, C=300, estragado com peso 2; modelo `babae5426604…`.
- **Documentos:** fusão com pesos semântica 0,5, palavras 1,0, título 1,0; 4 trechos por resposta; base `ab63ecdfe3ff…`; respostas avaliadas por regras (sem LLM).
- **Explicação:** prompt `explicacao-v1`, LLM padrão `claude-opus-5-5`.

## Reproduzir em outra máquina (cerca de 5 minutos, sem retreinar)

```bash
make setup
.venv/bin/dvc remote modify --local freshness gdrive_client_secret '<SECRET enviado em privado>'
.venv/bin/dvc pull baixar_receitas preparar_receitas treinar_frescor baixar_documentos preparar_documentos
make index docs-index    # índices (baixa o modelo de embeddings na primeira vez)
make restaurar           # registra e promove pelo portão
make status
make app
```

O número da versão depende do histórico de cada registro; numa máquina nova, as três saem como v1.
As 14 mil fotos só são necessárias para retreinar: `.venv/bin/dvc pull datasets/freshness/organized.dvc`.
