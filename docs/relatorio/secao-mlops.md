# MLOps e LLMOps

*Responsável: Pedro (Engenheiro de ML / MLOps, papéis R6 e R7 de Kreuzberger, Kühl e Hirschl, 2023).*

## 1. Problema

O ZeroDesperdício tem componentes que mudam com o tempo: um **modelo treinado** (frescor de frutas e hortaliças) e componentes de **recuperação e LLM** (configuração da busca de receitas e prompt da explicação). Para cada versão nova queremos saber se ela **melhorou ou piorou**, se dá para **reproduzi-la** e, se errar mais, **voltar** rapidamente. A decisão está no ADR 0007.

## 2. O que foi construído

| Peça | Como funciona | Onde |
|---|---|---|
| Registro de versões | MLflow (SQLite local): parâmetros, métricas, artefatos, commit, `git_dirty` e identidade do conjunto de avaliação | `mlops/registry.py` |
| Marca de produção | Alias `producao`; o app carrega a busca de receitas, a busca de documentos e o classificador marcados e, se o registro falhar, usa o padrão e avisa | `mlops/rag.py`, `mlops/documentos.py`, `mlops/frescor.py` |
| Portão de promoção | Mínimos, máximos, métricas só de comparação e tolerância, no mesmo conjunto de avaliação (mesmos dados). Se a base muda de propósito, a promoção exige `CONJUNTO_NOVO=1` e motivo | `mlops/gates.py` |
| Volta atrás | Devolve a marca a uma versão que já esteve em produção, com motivo | `make rollback` |
| Pipeline | `dvc.yaml`: receitas e documentos (baixar → preparar → indexar → avaliar) e treino do frescor; saídas no remote do grupo | `make repro` |
| Outra máquina | Recria as versões em produção a partir dos relatórios e do `dvc pull`, pelo portão, sem retreinar | `make restaurar` |
| Retreino | Base do DVC mais as correções das pessoas; registra e passa pelo portão | `make retrain` |
| Integração contínua | A cada PR: testes e portão sobre os relatórios versionados | `.github/workflows/ci.yml` |
| LLMOps | Versão e hash do prompt; por chamada: origem, motivo de cair para regras, tempo, tokens e custo estimado, sem dados da despensa nem o texto da pergunta | `telemetry.py` |
| Monitoramento e retorno | Aba "Monitoramento" (modo técnico, `?tecnico=1`); a pessoa diz como o alimento estava; aviso de retreino com 50 erros novos ou mais de 20% nas últimas 30 análises | `feedback.py` |
| Empacotamento | `docker compose up`: app e interface do MLflow | `Dockerfile` |

### Modelos registrados e portões

| Modelo | Portão (mínimos; tolerância) | Conjunto de avaliação |
|---|---|---|
| `zd-rag-receitas` | recall@10 ≥ 0,80 e MRR ≥ 0,45; 0,02 | 300 receitas "known item" (semente 42) |
| `zd-frescor` | F1 macro ≥ 0,85 e recall de estragado ≥ 0,85; 0,01 | fotos originais separadas por foto |
| `zd-explicacao` | citações válidas ≥ 95%; afirmações de segurança = 0 | 30 despensas fixas |
| `zd-rag-documentos` (avaliação do Gabriel) | página no top 5 ≥ 0,80; MRR ≥ 0,65; roteador ≥ 0,90; citações ≥ 0,95; página citada ≥ 0,70; afirmações de segurança = 0 | 30 perguntas e 50 de roteamento |

## 3. Resultados

**Recuperação de receitas.** Recall@10 de 0,81 e MRR de 0,489 no modo híbrido; quando a pessoa escreve uma preferência, 0,76 e 0,447 (medido desde a revisão do portão). A busca só por embeddings teve recall@10 de 0,19 e a só por ingredientes, 0,88: o ranking do app favorece o que a pessoa consegue fazer agora, não a receita sorteada.

**O portão em ação.** Uma configuração deliberadamente pior (só similaridade semântica) foi **recusada**; depois, uma promoção e uma volta atrás ficaram registradas no log.

**Documentos.** A página certa aparece entre as 5 primeiras em 87% das perguntas (MRR 0,744), contra 30% da busca só por embeddings; o roteador acertou as 50 perguntas.

**Frescor: dois casos de avaliação enganosa.**

1. O primeiro relatório do classificador indicava F1 de 0,983, com variações da mesma foto no treino e no teste. Corrigido, caiu para 0,950 em 20 fotos.
2. Mesmo esse número não se sustentou: em 1.051 fotos da base AgriFreshNET o modelo teve **F1 de 0,493** e mostrava "impróprio" para metade das frescas. Um teste pequeno não representava o uso.

No retreino, a base tem cópias aumentadas (8.929 de 14.120 imagens), então dividimos **por foto original**. A primeira candidata, com a regularização padrão, teve F1 0,803 e **não passaria no portão**; não mexemos no limite. A regularização `C` passou a ser escolhida numa validação tirada do treino, mantendo o peso 2× para estragado.

| Modelo (mesmo teste, 1.051 fotos) | F1 macro | Recall de estragado | Frescas mostradas como "impróprio" |
|---|---|---|---|
| Treino inicial (79 fotos) | 0,493 | 0,934 | 51% |
| CLIP sem treino (linha de base) | 0,684 | 0,892 | — |
| **v2 em produção** | **0,888** | **0,953** | **13%** |

Fora do domínio do treino (79 amostras externas, de origem não registrada e ainda em auditoria), a v2 teve F1 0,808 e recall 0,947, mas ainda mostrou "impróprio" para 27% das frescas.

**Reprodutibilidade.** `dvc repro` refez o treino com métricas e conjunto de teste idênticos. Num clone novo, `dvc pull`, índices e `make restaurar` levaram cerca de 5 minutos até o app rodar com as três versões.

## 4. Princípios de MLOps

| Princípio (Kreuzberger et al., 2023) | No projeto |
|---|---|
| P1 CI/CD | GitHub Actions a cada PR; deploy local com Docker, sem CD automático |
| P2 Orquestração | pipeline DVC e `Makefile`; sem orquestrador dedicado |
| P3 Reprodutibilidade | `uv.lock`, `dvc.lock`, divisão determinística, commit em cada versão |
| P4 Versionamento | código no git, dados no DVC, modelos e configurações no MLflow |
| P5 Colaboração | PRs revisados e ADRs |
| P6 Treino contínuo | `make retrain` com gatilho por correções; a execução é manual |
| P7 Metadados | parâmetros, métricas, conjunto de avaliação e linhagem por versão |
| P8 Monitoramento | respostas do LLM barradas, recusas, erros, tempo, tokens e erros da visão |
| P9 Feedback | correções das pessoas viram dados de treino |

Não adotamos feature store, Kubernetes nem servidor de inferência: não se justificam para um app de uma máquina e um modelo pequeno.

## 5. Limitações

- **"Semi fresco" aparece como "impróprio" em 84% dos casos** na versão em produção (v2). Um modelo de três classes reduz para 8%, mas mostra mais alimentos podres como "consumir urgente" (0,3% para 5,1%). O portão aprovaria, porque não mede esse erro; a equipe não adotou, e ele fica como opção (`make retrain CLASSES=3`).
- **Erro varia por produto:** frescas mostradas como "impróprio" vão de 0% (pepino e melão-de-são-caetano) a 29% (berinjela); tomate 17%, banana 9%.
- **Domínio:** a base tem 8 produtos fotografados em condições controladas.
- **Fotos do grupo:** não foram feitas. As 79 amostras usadas como teste externo não têm origem nem licença registradas, e os nomes de parte delas indicam bancos de imagens.
- **O prompt e o modelo do LLM** não voltam pela marca `producao`: voltar neles é voltar o código.
- **`zd-explicacao`** tem avaliação pronta, mas nenhuma versão: faltou chave de API. A checagem de "afirmação de segurança" usa padrões de texto e não pega toda formulação.
- **Registro local por máquina**; a marca `producao` não é compartilhada.
- **Correções ficam no computador** de quem usou o app; o gatilho avisa, mas não retreina sozinho.
- **Custo** é estimativa pelo preço de tabela, sem considerar cache.
