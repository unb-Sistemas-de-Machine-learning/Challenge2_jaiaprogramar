# ADR 0005 — Classificador de frescor: embeddings do CLIP + modelo leve

**Status:** Proposto · 19/11/2026

## Contexto
Reconhecer qualquer alimento numa foto é um problema amplo e caro. A pergunta útil para o app é mais estreita: este item de hortifrúti parece fresco ou começando a estragar? A máquina de desenvolvimento não tem GPU e o projeto evita PyTorch (ADR 0001).

## Decisão
- Extrair um vetor de cada foto com o CLIP ViT-B/32 em ONNX (`Qdrant/clip-ViT-B-32-vision`, via fastembed, ~340 MB, CPU).
- Treinar um classificador leve (regressão logística, scikit-learn) sobre esses vetores.
- Linha de base obrigatória: o mesmo CLIP sem treino (zero-shot), comparando a foto com textos como "foto de tomate estragado".
- Dados: base pública "saudável × podre" de frutas e hortaliças (candidata: *Fruit and Vegetable Diseases*, Kaggle, 14 produtos; licença a confirmar) somada a fotos tiradas pelo grupo.

## Consequências
- Treino em segundos na CPU: dá para registrar muitas versões e comparar (ADR 0007).
- Fotos de banco de imagens diferem de fotos de cozinha; por isso as fotos do grupo entram no conjunto de teste fixo.
- Métricas: F1 por classe e matriz de confusão. Errar "estragado" como "fresco" pesa mais e é acompanhado à parte.

## Atualização de 08/12 — 3 classes como opção, não adotada
O treino de 2 classes juntava "semi fresco" e "podre", e a tela derivava três estados de uma probabilidade: 84% dos
semi frescos apareciam como impróprios. A opção (`make retrain CLASSES=3`) usa 3 classes (fresco, passando, estragado), uma por estado; só é
"fresco" se a chance de não estar fresco for menor que 50%. Peso e regularização escolhidos numa validação do treino,
exigindo recall de não fresco no máximo 1 ponto abaixo do modelo de 2 classes. O portão continua medindo fresco × não
fresco. Números e perdas em `docs/relatorio/4-visao.md`. O código anterior não carrega esse formato (usa o modelo do
repositório), para não ler estragado como fresco.

As fotos do grupo previstas acima não foram feitas. O teste externo usa as 79 amostras de `data/freshness_samples/`,
de origem e licença ainda não registradas.

**Decisão:** manter 2 classes na entrega. A opção de 3 mostra mais alimentos podres como "consumir urgente"
(0,3% para 5,1%), o erro mais sério, e vai pior nas amostras externas. O padrão do pipeline continua em 2 classes.
