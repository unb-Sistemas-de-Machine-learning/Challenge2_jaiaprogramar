# ADR 0007 — MLOps: registro de versões, portão de promoção e volta atrás

**Status:** Proposto · 19/11/2026 · desenho completo em `docs/superpowers/specs/2026-11-19-mlops-design.md`

## Contexto
O sistema tem um modelo treinado (classificador de frescor) e componentes com LLM (RAG e explicação). Precisamos saber se cada versão nova melhora ou piora e voltar rapidamente quando uma versão nova errar mais ou alucinar.

## Decisão
- **MLflow** registra cada treino e cada avaliação: versão dos dados, parâmetros, commit do código, métricas e artefatos.
- **Registro de modelos** com a marca (alias) `producao`. O app carrega sempre a versão marcada.
- **Portão de promoção:** uma versão candidata só recebe a marca se atingir os mínimos e não piorar além da tolerância em relação à versão em produção, no mesmo conjunto fixo de avaliação. Limites em arquivo versionado.
- **Volta atrás** = devolver a marca `producao` a uma versão que já esteve em produção, com um comando; cada promoção e retorno fica registrado. Uma versão recusada pelo portão, ou que nunca foi promovida, não entra por volta atrás.
- O mesmo vale para a configuração do RAG e o prompt do LLM (LLMOps).
- **DVC** versiona os dados e encadeia o pipeline; **CI** roda testes e o portão a cada PR.

## Consequências
- Toda versão em produção é reproduzível (dados + código + parâmetros). A tag `git_dirty` avisa quando a versão foi avaliada com código não commitado.
- Conjuntos de avaliação fixos precisam ser mantidos e nunca usados no treino.
- O registro é local: `mlruns/` (SQLite e artefatos), ignorado no git, na raiz do projeto. Pode ser trocado por outro servidor com `MLFLOW_TRACKING_URI`, sem mudar código.
- Onde ficam o servidor do MLflow e o armazenamento do DVC (compartilhado ou local) continua em aberto: hoje cada máquina tem o seu registro, então versões e a marca `producao` não são compartilhadas entre o grupo.
- Se o registro estiver vazio ou fora do ar, o app usa a configuração padrão do código e avisa; nunca para por causa do MLflow.
- `zd-rag-receitas` e `zd-frescor` têm versões em produção e o app carrega as duas; `zd-explicacao` tem a avaliação pronta, mas ainda sem versão (precisa de chave de API).

## Atualização de 07/12
- Pipeline em `dvc.yaml`; `make retrain` treina o frescor com a base do DVC e as correções do app, registra e passa pelo portão.
- Frescor: divisão treino/teste **por foto original** (a base tem cópias aumentadas) e `C` escolhido numa validação do treino. Os limites do portão não mudaram.
- CI confere as métricas dos relatórios versionados.
- Gatilho de retreino: 50 erros novos apontados pelas pessoas, ou mais de 20% nas últimas 30 análises. Avisa; não retreina sozinho.
- Revisão do portão: métricas só de comparação (`comparar`), mesmos dados no identificador do conjunto, `CONJUNTO_NOVO` para mudança intencional, e promoção ou volta atrás tudo ou nada.
- `zd-rag-documentos`: o app passa a usar pesos e número de trechos da versão em produção; a CI confere o relatório.
- `make restaurar` recria as versões numa máquina nova; o registro continua local.
