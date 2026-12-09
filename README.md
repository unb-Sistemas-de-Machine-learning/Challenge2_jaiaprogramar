# ZeroDesperdício

Assistente de IA que ajuda a decidir **o que fazer com os alimentos de casa antes que estraguem**: prioriza o que vence primeiro e sugere receitas reais, com justificativa e fonte.

Challenge 2 · Big Idea "Qualidade de Vida". Visão geral do projeto: [ZeroDesperdicio_visao_geral.pdf](ZeroDesperdicio_visao_geral.pdf).

## Experimente o app

**[zerodesperdicio.chilecentral.cloudapp.azure.com](https://zerodesperdicio.chilecentral.cloudapp.azure.com)**: abra no navegador, sem instalar nada. A tela se adapta ao celular, e o endereço usa HTTPS, que a câmera exige.

- **Despensa compartilhada:** quem abre o link vê e altera a mesma lista. Não coloque dados pessoais.
- **Para a banca:** acrescente `?tecnico=1` ao endereço para ver o estado dos modelos, o rastro dos agentes e o monitoramento.
- **Pode estar fora do ar:** a máquina gasta crédito estudantil enquanto está ligada, e a equipe pode desligá-la depois da apresentação. Se o link não abrir, rode o app localmente com o `make app`, na próxima seção.

**Onde está hospedado:** numa máquina virtual do Azure (Azure for Students, região Chile Central, 2 vCPU e 4 GB de memória), em dois containers Docker: o app e um proxy Caddy que emite o certificado HTTPS automaticamente. Os arquivos de publicação estão em [`deploy/`](deploy/README.md) e o script em `scripts/publica_azure.sh`. O `deploy/README.md` explica também como voltar à versão anterior.

> **Estado: MVP de demonstração (v0.1, 11/11/2026).** Cobre o RAG e o sistema multiagentes (semanas 2 e 3 do roadmap). O registro de versões do RAG no MLflow, com portão de promoção e volta atrás, também está pronto (seção MLOps). Visão computacional, DVC no pipeline, CI e retreino ficam para as próximas semanas.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/) e Python 3.10 ou mais novo.

```bash
make setup    # cria .venv e instala as dependências
make fetch    # baixa o Livro de receitas do Wikilivros (~5 min; respeita o limite da API e é retomável)
make build    # gera data/processed/recipes.jsonl + manifest.json
make index    # gera o índice vetorial (baixa o modelo de embeddings, ~220 MB, na 1ª vez)
make eval     # mede a recuperação -> reports/retrieval_eval.json e registra uma candidata no MLflow
make app      # abre a interface em http://localhost:8501
make test     # roda os testes
make testar-navegador   # opcional: abre o app num navegador sem interface, com webcam simulada
```

**Com Docker.** Gere os dados uma vez fora do container (`make setup fetch build index`, e `make eval` para ter uma versão no registro). Depois:

```bash
docker compose up --build    # app em http://localhost:8501 e MLflow em http://localhost:5000
docker compose down
```

A imagem traz só o código e as dependências (instaladas do `uv.lock`); `data/`, `reports/` e `mlruns/` entram por volume, e a chave do LLM vem do `.env`, se existir. O `mlruns/` é montado no mesmo caminho do host, então o container enxerga as versões registradas fora dele (rode o `docker compose` a partir da raiz do projeto).

**LLM (opcional).** Sem chave, a explicação é montada por regras e o resto funciona igual. Para ligar, copie `.env.example` para `.env` e preencha `ANTHROPIC_API_KEY`. O modelo padrão é `claude-opus-5-5`; troque com `ZD_LLM_MODEL`.

## O que já funciona

| Parte | O que faz |
|---|---|
| Pipeline de dados | API do Wikilivros → wikitexto bruto (`data/raw`) → receitas normalizadas (`data/processed`) + manifesto com hashes, estatísticas e licença |
| Normalização de ingredientes | "3 xícaras (chá) de açúcar" → `açúcar`, 3, xícara; plural, acento, sinônimos (maisena → amido de milho) |
| Agente Despensa | validade e urgência por regras fixas; itens vencidos nunca entram nas sugestões |
| Agente Restrições | alergias e restrições (palavra solta ou grupo: lactose, glúten, frutos do mar, carne); erra para o lado seguro |
| Agente Receitas | recuperação híbrida (embeddings multilíngues no ChromaDB + índice invertido de ingredientes) e ranking determinístico |
| Agente Explicação | LLM redige a justificativa citando `[R1]`, `[R2]`…; se falhar, recusar ou citar receita inexistente, cai para regras |
| Interface | despensa, sugestões com fonte e licença, rastro dos agentes, comparação LLM × RAG, painel de dados e métricas |

Ranking: `pontuação = 0,5 × cobertura + 0,4 × urgência aproveitada + 0,1 × similaridade` (com "vontade" preenchida: 0,4 · 0,3 · 0,3).

## Dados

- **Fonte:** [Wikilivros — Livro de receitas](https://pt.wikibooks.org/wiki/Livro_de_receitas), licença [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.pt). Cada sugestão mostra o link da página e a data da revisão.
- **Números da base atual:** 2.058 páginas → 2.088 receitas (412 de bebidas alcoólicas ficam fora por decisão do projeto; 5 duplicatas removidas). 1,9% das linhas de ingrediente ficam sem ingrediente reconhecido.
- **Conferência manual:** 93 de 100 linhas sorteadas normalizadas corretamente; os erros encontrados viraram casos de teste.

## Métricas medidas

Teste "known item" (300 receitas sorteadas, semente 42): a despensa recebe 70% dos ingredientes de uma receita e medimos se ela volta entre as k primeiras.

| Modo | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| só semântica (embeddings) | 0,06 | 0,13 | 0,19 | 0,09 |
| só ingredientes (índice invertido) | 0,71 | 0,85 | 0,88 | 0,77 |
| híbrida + ranking (usada no app) | 0,33 | 0,72 | 0,81 | 0,49 |

Leitura: embeddings sozinhos não bastam para "lista de ingredientes → receita". O ranking do app perde para a busca por ingredientes nesse teste porque ele favorece receitas que a pessoa consegue fazer **agora** (maior cobertura, uso do que vence) e não a receita "certa" do sorteio. Precisamos de uma métrica alinhada ao objetivo (cobertura e itens urgentes aproveitados, avaliados com usuários) — ponto a discutir com o professor.

## MLOps (registro, portão e volta atrás)

Decisão em [ADR 0007](docs/adr/0007-mlops-registro-portao-e-retorno.md); desenho em `docs/superpowers/specs/2026-11-19-mlops-design.md`. O MLflow guarda cada versão candidata (parâmetros, métricas, configuração, commit, conjunto de avaliação e a tag `git_dirty`, que diz se havia alterações não commitadas no código). Uma versão só vira a **produção** (marca `producao`) se passar pelo portão: atingir os mínimos e não piorar além da tolerância contra a produção atual, no mesmo conjunto de avaliação. Os limites ficam em `mlops/gates.yaml` (mudar exige ADR).

| Modelo registrado | O que é | Métricas do portão | Estado |
|---|---|---|---|
| `zd-rag-receitas` | configuração da recuperação (pesos do ranking, modelo de embeddings) | `hybrid_recall_at_10` ≥ 0,80 e `hybrid_mrr` ≥ 0,45; tolerância 0,02 | ligado: `make eval` registra, o app lê |
| `zd-frescor` | classificador de frescor (Vitor): modelo `.joblib` + relatório do treino | `f1_macro` ≥ 0,85 e `recall_estragado` ≥ 0,85; tolerância 0,01 | ligado: `make retrain` treina e registra; o app lê a versão em produção |
| `zd-explicacao` | prompt e explicação com LLM | `citacoes_validas` ≥ 0,95 e `afirmacoes_seguro` = 0; tolerância 0,02 | avaliação pronta (`make eval-explicacao`, precisa de chave); sem versão |
| `zd-rag-documentos` | busca nos documentos, roteador e resposta com citação de página (Gabriel, ADR 0010) | `hybrid_page_recall_at_5` ≥ 0,80, `hybrid_mrr` ≥ 0,65, `roteador_acuracia` ≥ 0,90, `citacoes_validas` ≥ 0,95, `pagina_citada_correta` ≥ 0,70 e `afirmacoes_seguro` = 0; tolerância 0,02 | ligado: `make docs-eval` registra (fidelidade só com chave da API) |

```bash
make eval                                              # mede e registra uma candidata (vN)
make registrar-frescor                                 # registra o último treino de visão como candidata de zd-frescor
make status                                            # mostra a versão em produção de cada modelo
make promote  MODEL=zd-rag-receitas VERSION=2 MOTIVO="pesos novos"   # passa pelo portão
make rollback MODEL=zd-rag-receitas VERSION=1 MOTIVO="v2 piorou"     # volta para uma versão que já esteve em produção; motivo obrigatório
make restaurar                                         # máquina nova: recria as versões em produção (ver docs/versoes-producao.md)
make mlflow-ui                                         # interface do MLflow (mesmo registro do CLI) em http://localhost:5000
```

**Retreino e pipeline.** Versões da entrega em [docs/versoes-producao.md](docs/versoes-producao.md).

```bash
.venv/bin/dvc pull datasets/freshness/organized.dvc   # base de frescor (precisa do client secret do remote)
make retrain      # treina com a base e as correções do app, registra e passa pelo portão
make repro        # refaz as etapas do dvc.yaml que mudaram
make portao       # o que a CI confere: métricas dos relatórios versionados
```

A aba "Câmera" usa o `zd-frescor` em produção. Depois de cada análise, a pessoa pode dizer como o alimento estava: a foto fica em `data/feedback/` (local, sem metadados) e entra no próximo `make retrain`. A aba "Monitoramento" (modo técnico, `?tecnico=1`) avisa quando vale retreinar. **Limitação:** o que a base chama de "semi fresco" costuma aparecer como "impróprio".

**Outra máquina, sem retreinar:** passos em [docs/versoes-producao.md](docs/versoes-producao.md). Roteiro da demonstração em [docs/apresentacao-mlops.md](docs/apresentacao-mlops.md).

**Quando a base muda de propósito.** O portão só compara versões avaliadas nos mesmos dados. Depois de atualizar a base, use `make promote ... CONJUNTO_NOVO=1 MOTIVO="..."`: valem só os limites absolutos, o motivo é obrigatório e o log registra `promocao_conjunto_novo`. No `gates.yaml`, a chave `comparar` lista métricas sem mínimo acordado (hoje `pref_hybrid_recall_at_10` e `pref_hybrid_mrr`, a busca com preferência), que só não podem piorar.

**Treino inicial do classificador.** Depois de `python -m zerodesperdicio.vision.train_classifier`, o `make registrar-frescor` guarda no MLflow o relatório (`reports/vision_eval.json`), o modelo (`models/freshness_classifier.joblib`, com o sha256 nos parâmetros) e as métricas do conjunto de teste. O conjunto de avaliação é identificado pelas fotos de teste (`fotos_teste:n=…:arquivos=<hash>`): um retreino só é comparado com a produção se usar as mesmas fotos de teste. O modelo da versão em produção pode ser baixado com `registry.artifact_file(registry.production("zd-frescor"), "freshness_classifier.joblib")`.

O CLI sai com código 1 quando o portão recusa (e mostra as razões); o make mostra o erro e sai com status diferente de zero. `make rollback` só aceita versões que já estiveram em produção. Ela não reavalia o portão, porque essas versões já passaram por ele quando foram promovidas; uma versão recusada, ou que nunca foi promovida, só entra por `make promote`. Promover a versão que já está em produção, ou voltar para ela, não faz nada e não gera evento no log. Se `promote` ou `rollback` falharem por versão ou modelo inexistente, a marca não muda.

**Exemplo de fluxo.** Para testar pesos novos sem editar código, grave um JSON com a configuração (`RagConfig`) e avalie com `--config`. O `embedding_model` do JSON precisa ser o mesmo do índice; se for diferente, a avaliação aborta. O `make eval` não repassa argumentos, então use o comando direto:

```bash
.venv/bin/python -m zerodesperdicio.evaluation retrieval --config arq.json --registrar
make status
make promote MODEL=zd-rag-receitas VERSION=2 MOTIVO="pesos novos"   # APROVADO ou RECUSADO, com as razões
make rollback MODEL=zd-rag-receitas VERSION=1 MOTIVO="queda de qualidade"
```

**Atenção ao `$` no MOTIVO.** O make expande `$` nos valores da linha de comando: escreva `$$` para um `$` literal (ex.: `MOTIVO="custo de $$5"`). Aspas e crases não são interpretadas pelo shell.

**Onde ficam as coisas**
- `mlruns/` (banco SQLite `mlflow.db` e artefatos): local e ignorado no git, na raiz do projeto (ou em `$ZD_HOME`, se definido), de qualquer pasta que o comando rode. `make mlflow-ui` abre esse mesmo registro.
- `reports/promocoes.jsonl`: uma linha por promoção, recusa ou volta atrás (quando, modelo, ação, de/para, quem, motivo, razões, métricas). Não vai para o git (está no `.gitignore`): o log é local por máquina enquanto o armazenamento compartilhado estiver em aberto.
- `MLFLOW_TRACKING_URI`: aponta para outro servidor do MLflow em vez do SQLite local. Nesse caso, `make mlflow-ui` só mostra o endereço do servidor.

**No app.** O app carrega a configuração do `zd-rag-receitas` marcada como `producao` e mostra a versão na aba "Dados e métricas" do modo técnico (acrescente `?tecnico=1` ao endereço; quem usa o app vê só Despensa, Receitas, Câmera e Dúvidas). Se o registro estiver vazio, sem a marca, fora do ar ou incompatível, o app **não para**: usa a configuração padrão do código e mostra um aviso. A tabela "Qualidade da recuperação" mostra a avaliação registrada com a versão em produção (e não a última rodada local, que pode ser de uma candidata recusada); sem versão em produção, mostra a última avaliação local, com aviso. Promoções e voltas atrás só valem depois de reiniciar o app.

**Monitoramento (LLMOps).** Cada explicação e cada pergunta da aba Dúvidas gera uma linha em `data/telemetry/llm_calls.jsonl` (local, fora do git, sem dados da despensa): se veio do LLM ou das regras, modelo, versão e hash do prompt (`explain.PROMPT_VERSION`), motivo de cair para regras e tempo. A aba "Monitoramento" mostra a versão em produção de cada modelo e, para as explicações, quantas respostas do LLM foram **barradas** (não citaram as receitas recuperadas ou citaram uma que não existe: sinal de alucinação), recusas, erros e o tempo p95, inclusive por versão do prompt. Ao mudar o prompt, suba a `PROMPT_VERSION` para poder comparar. As perguntas aparecem em um bloco separado (`tipo: pergunta`, prompt `docs_answer.PROMPT_VERSION`), sem o texto da pergunta.

## Arquitetura do Sistema

A arquitetura do **ZeroDesperdício** integra captura de imagens no Streamlit, processamento de visão computacional em dois fluxos especializados, atualização da despensa e roteamento RAG sobre duas bases de conhecimento, com rastreabilidade via MLflow, DVC e CI/CD.

> O diagrama mostra o **desenho-alvo**. Cada item abaixo diz se já está no código (✅) ou se ainda vai ser feito (🔜).

![Arquitetura Técnica: ZeroDesperdício](docs/images/arquitetura-zerodesperdicio.jpeg)

### Componentes e Fluxos Principais

1. **Frontend (`app/streamlit_app.py`, `src/zerodesperdicio/app_support.py`):**
   - ✅ Despensa, sugestões, rastro dos agentes e painel de dados e métricas.
   - ✅ Aba **Câmera** (`camera_ui.py`, `camera_support.py`): captura via `st.camera_input` ou envio de arquivo, com seleção explícita entre **Produto industrializado** e **Fruta ou hortaliça** (ADR 0004). Nada é salvo sem a pessoa confirmar.

2. **Camada de Visão e Agente de Visão (`src/zerodesperdicio/vision/`):**
   - ✅ **Fruta ou hortaliça:** embeddings **CLIP (ONNX, em CPU)** associados a um classificador leve (`vision/agent.py`, `vision/train_classifier.py`). Hoje o classificador devolve três estados: `fresco`, `consumir_urgente` e `improprio_para_consumo`. O sistema nunca atesta segurança alimentar: só mostra alerta para conferência e uso prioritário.
   - ✅ **Produto industrializado, regras e confirmação:** `validade.py` acha a validade no texto lido (separando fabricação e lote) e a tela pede **confirmação humana** antes de gravar. Sem motor de OCR instalado, a mesma tela aceita a data digitada.
   - ✅ **Motor de OCR:** RapidOCR por padrão, escolhido por comparação medida (ADR 0011). Acertou a data em 35 de 84 fotos e não sugeriu data errada nas demais, então a digitação continua disponível. `ZD_OCR=tesseract|claude` troca o motor; com `claude`, a foto é enviada à API.

3. **Despensa e Priorização (`src/zerodesperdicio/pantry.py`, `ranking.py`, `pipeline.py`):**
   - ✅ A validade e a urgência de cada item vêm de regras fixas, e itens vencidos nunca entram nas sugestões.
   - ✅ O alerta de frescor antecipa a data do item na despensa (nunca a estende) e guarda a origem do alerta; a data confirmada na câmera preenche o item (ADR 0008). O Agente de Visão entra no orquestrador por `Orchestrator.analisar_foto`.
   - ✅ Itens com alerta de frescor (ou perto de vencer) têm atalho na aba **Dúvidas**: o roteador consulta os documentos de conservação e as receitas do alimento (ADR 0010).

4. **Orquestrador, Roteador e Fontes de Conhecimento (`src/zerodesperdicio/agents.py`, `index.py`, `rag_config.py`):**
   - ✅ **Base de Receitas:** 2.088 receitas extraídas do Wikilivros, com recuperação híbrida, ranking e explicação com citações.
   - ✅ **Guia Alimentar e Cartilhas (`docs_pipeline.py`, `docs_index.py`):** trechos com a página de origem e busca híbrida (embeddings + BM25 + título), ADR 0009. `make docs` baixa os PDFs, gera os trechos, o índice e roda a avaliação.
   - ✅ **Roteador (`router.py`):** regras fixas decidem entre receitas, documentos ou as duas (alimento "ficando mole", "começando a estragar" ou com alerta de frescor vai para as duas), ADR 0010.
   - ✅ **Resposta com citação de página (`docs_answer.py`):** o LLM cita os trechos como `[D1]` (fonte e página); sem citação, com citação inexistente ou afirmando que um alimento está seguro, a resposta é barrada e a pessoa vê a resposta por regras, que também cita a página. Aba **Perguntas** no app, com atalho para itens vencendo ou com alerta.

5. **MLOps, LLMOps e Governança (`src/zerodesperdicio/mlops/`, `mlops/gates.yaml`, `.github/workflows/ci.yml`):**
   - ✅ **MLflow (`registry.py`):** registro de versões, métricas e configuração, com a marca `producao` e volta atrás (rollback) com motivo. Hoje `zd-rag-receitas`, `zd-frescor` e `zd-rag-documentos` (busca, roteador e citações dos documentos) entram no registro.
   - ✅ **Portões de promoção (`gates.py`, `mlops/gates.yaml`):** promoção condicionada a métricas mínimas e não regressão.
   - ✅ **DVC:** o dataset de frescor fica fora do Git, em um remote no Google Drive (`dvc pull`), e `dvc.yaml` encadeia o pipeline.
   - ✅ **CI (GitHub Actions):** a cada Pull Request e a cada push na `main`, confere o `gates.yaml`, compara os relatórios versionados com os mínimos e roda os testes. A CI **não** retreina os modelos.

### Decisões de Arquitetura (ADRs)

O detalhamento e as justificativas de cada escolha estão documentados em [`docs/adr/`](docs/adr/README.md), incluindo:
- [`0004-camera-com-dois-usos.md`](docs/adr/0004-camera-com-dois-usos.md)
- [`0005-classificador-de-frescor.md`](docs/adr/0005-classificador-de-frescor.md)
- [`0006-rag-com-duas-bases-e-roteamento.md`](docs/adr/0006-rag-com-duas-bases-e-roteamento.md)
- [`0007-mlops-registro-portao-e-retorno.md`](docs/adr/0007-mlops-registro-portao-e-retorno.md)

## Estrutura

```
src/zerodesperdicio/   pipeline.py · wikibooks.py · ingredients.py · ingredient_rules.py · pantry.py
                       ranking.py · index.py · llm.py · explain.py · agents.py · evaluation.py
                       rag_config.py · app_support.py · validade.py · camera_support.py · camera_ui.py
                       mlops/ (gates.py · registry.py · rag.py · __main__.py)
app/streamlit_app.py   interface
mlops/gates.yaml       limites do portão de promoção
tests/                 testes (pytest), sem rede
docs/adr/              decisões de arquitetura
docs/superpowers/plans plano de implementação deste MVP
```

## Próximos passos

- Melhorar a leitura da data de validade, medindo em fotos novas.
- Rever o classificador de três classes (`make retrain CLASSES=3`) com fotos reais e avaliar o `zd-explicacao`.
- Métrica de utilidade com usuários reais e meta numérica para cada métrica.
