# 4. Visão computacional

*Rascunho para revisão de Vitor.*

**Pergunta estreita de propósito:** esta fruta ou hortaliça parece fresca ou está se perdendo? (ADR 0005)

**Modelo.** Vetor de cada foto pelo CLIP ViT-B/32 (ONNX, CPU) e regressão logística por cima. Linha de base: o
mesmo CLIP sem treino.

**Evolução, no mesmo teste de 1.051 fotos originais** (o teste pequeno do início enganava: 0,95 em 20 fotos):

| Modelo | F1 macro (fresco × não fresco) | Recall de não fresco | "Semi fresco" mostrado como "impróprio" |
|---|---|---|---|
| CLIP sem treino | 0,684 | 0,892 | — |
| Treino inicial (79 fotos) | 0,493 | 0,934 | 58% |
| v2: base AgriFreshNET, 2 classes (**em produção**) | 0,888 | 0,953 | 84% |
| 3 classes (experimento, não adotado) | 0,903 | 0,956 | 8% |

**Por que não adotamos 3 classes.** A favor: cada estado da tela vira uma classe, e frescas mostradas como
"impróprio" caem de 13,5% para 2,6%. Contra, e decisivo: alimentos podres mostrados como "consumir urgente" sobem
de 0,3% para 5,1%, e nas 79 amostras externas o F1 cai de 0,808 para 0,752. Fica como opção
(`make retrain CLASSES=3`) para ser revista com mais fotos de verdade.

**Limites.** Oito produtos fotografados em condições controladas; o app nunca diz que um alimento é seguro.

> **Confirmar antes de entregar:** as 79 imagens de `data/freshness_samples/` não têm origem nem licença
> registradas. O PR #1 as descreve como fotos reais de bancada e geladeira, mas nomes como `*_unsplash_*` e
> `wiki_*` indicam que ao menos parte veio da internet. Registrar fonte e licença, ou retirá-las.

**Data de validade (OCR).** Comparação em 12 fotos de embalagens, pelo acerto exato da data (ADR 0011):

| Motor | Acerto | Sem leitura | Data errada |
|---|---|---|---|
| RapidOCR (adotado) | 5 de 12 | 7 | 0 |
| Tesseract | 0 de 12 | 12 | 0 |
| Claude (visão) | não avaliado (conta sem saldo) | — | — |

Ressalvas: são poucas fotos; o pipeline foi ajustado nelas mesmas (de 3 para 5 acertos), então o número é
otimista; as fotos e o relatório da medição não estão versionados.

> **Confirmar antes de entregar:** o ADR diz que as 12 fotos são do grupo, e não há registro delas no repositório.
