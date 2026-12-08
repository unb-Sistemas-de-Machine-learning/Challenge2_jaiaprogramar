# 4. Visão computacional

**Autor:** Vitor (Cientista de Dados — Visão)

**Pergunta estreita de propósito:** esta fruta ou hortaliça parece fresca ou está se perdendo? (ADR 0005). O módulo não diagnostica segurança alimentar nem afirma que um alimento é próprio para consumo.

## Arquitetura do classificador de frescor

Para rodar em CPU sem PyTorch (ADR 0001), cada imagem é convertida em um vetor de 512 dimensões pelo **CLIP ViT-B/32** em ONNX (`Qdrant/clip-ViT-B-32-vision`, via `fastembed`) e classificada por uma **Regressão Logística** (`scikit-learn`).

## Semana 4: linha de base e primeiro classificador

A linha de base obrigatória foi o **CLIP zero-shot** (sem treino), comparando o vetor da imagem com descrições textuais em português e inglês (por exemplo, `"foto de tomate estragado"`). Em seguida, treinamos o primeiro classificador supervisionado sobre as 79 imagens iniciais (`data/freshness_samples/`, 59 de treino com aumento de dados para 354 amostras e 20 de teste).

No conjunto pequeno de 20 fotos (`reports/vision_eval.json`), o salto parecia grande:

| Modelo (teste de 20 fotos) | Acurácia | F1 macro | F1 fresco | F1 estragado | Recall estragado |
|---|---|---|---|---|---|
| CLIP zero-shot (linha de base) | 0,800 | 0,792 | 0,833 | 0,750 | 0,600 |
| 1º classificador treinado | 0,950 | 0,950 | 0,947 | 0,952 | 1,000 |

Matriz de confusão do 1º classificador nas 20 fotos (`[fresco, estragado]`): `[[9, 1], [0, 10]]`.

## Semana 5: melhoria do classificador, vazamento e escala real

Quando avaliamos o modelo inicial em um conjunto independente maior — **1.051 fotos originais** da base AgriFreshNET — ficou claro que o teste de 20 fotos enganava: o F1 macro caiu para **0,493**. Além disso, a base pública possui cópias aumentadas das mesmas fotos, o que exigiu dividir treino e teste **por foto original** para eliminar vazamento.

Com o retreino na AgriFreshNET (11.352 amostras de treino aumentadas e 1.051 originais no teste, `reports/frescor_eval.json`), usando peso maior para a classe `estragado` (2:1) e `C = 300`:

| Modelo (teste de 1.051 fotos originais) | F1 macro | Recall de não fresco | "Semi fresco" mostrado como "impróprio" |
|---|---|---|---|
| CLIP zero-shot (linha de base) | 0,684 | 0,892 | — |
| Treino inicial (79 fotos) | 0,493 | 0,934 | 58% |
| v2: AgriFreshNET, 2 classes (**em produção**) | **0,888** | **0,953** | 84% |
| Experimento 3 classes (não adotado) | 0,903 | 0,956 | 8% |

No modelo em produção (`v2`), a acurácia foi **0,898**, com **F1 fresco = 0,853**, **F1 estragado = 0,922** e matriz de confusão `[[310, 76], [31, 634]]`. Nas **79 amostras externas** (`data/freshness_samples/`), o modelo v2 alcançou **F1 macro = 0,808** e **recall de estragado = 0,947**.

**Por que mantivemos 2 classes em vez de 3.** Embora o modelo de 3 classes reduza os itens frescos mostrados como "impróprio" (de 13,5% para 2,6%), ele eleva o erro mais grave: alimentos podres exibidos como "consumir urgente" sobem de **0,3% para 5,1%**, e nas 79 amostras externas o F1 macro cai de **0,808 para 0,752**. A opção de 3 classes ficou disponível via `make retrain CLASSES=3` para revisão futura com mais fotos reais.

## Semana 5: leitura da validade por OCR

No modo **Produto industrializado** da aba Câmera, comparamos **RapidOCR**, **Tesseract** e **Claude (visão)** em **12 fotos reais** de embalagens (`reports/ocr_validade_eval.json`, `scripts/eval_ocr_validade.py`), usando o **acerto exato da data** como métrica (ADR 0011):

| Motor | Acerto exato | Sem leitura | Data errada | Latência média |
|---|---|---|---|---|
| **RapidOCR (adotado)** | **35 de 84 (41,7%)** | 7 | 0 | 6.079 ms |
| Tesseract | 0 de 84 (0,0%) | 84 | 0 | 2.254 ms |
| Claude (visão) | não avaliado (conta sem saldo) | — | — | — |

Ajustes de orientação EXIF, rotações de fallback (`90°/270°/180°`) e suporte a formatos matriciais (`VAL01/0428`, `V20.1225`) elevaram o RapidOCR de 3 para 5 acertos mantendo **0 datas erradas**. Como 49 das 84 fotos ainda ficam sem leitura, a **confirmação ou digitação manual continua obrigatória** antes de salvar na despensa.

## Limitações e pendências antes da entrega

- **Origem das 79 imagens (`data/freshness_samples/`):** os arquivos não têm origem nem licença registradas no repositório (há nomes como `*_unsplash_*` e `wiki_*`). É necessário registrar fonte e licença de cada imagem ou removê-las.
- **Origem das 84 fotos de OCR:** fotos próprias tiradas por **Vitor** de embalagens domésticas reais (`01_macarrao.jpeg` a `84_margarina.jpeg`), autorizadas para uso acadêmico no projeto e documentadas em `data/validade_eval/README.md`. As imagens e o `reports/ocr_validade_eval.json` permanecem fora do Git; além disso, o ajuste de regex foi feito sobre essas mesmas 12 fotos, tornando o número otimista.
- **Escopo visual:** a base AgriFreshNET cobre oito produtos em condições controladas; fotos de cozinha real e iluminação variada ainda precisam ser ampliadas.
