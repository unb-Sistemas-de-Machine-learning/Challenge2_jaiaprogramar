# ADR 0010 — Roteador por regras e resposta com citação de página

**Status:** Proposto · 07/12/2026 · Gabriel

## Contexto
O ADR 0006 pede um agente que decida entre a base de receitas e a de documentos, respostas que citem a página e uma avaliação de fidelidade. Falta decidir como o roteador decide, o que acontece quando o LLM não cita ou cita errado, e como uma versão nova entra (ou sai) de produção.

## Decisão
- **Roteador por regras fixas** (`router.py`), não por LLM, na linha do ADR 0002: expressões para pedido de receita, para conservação/higiene/alimentação saudável e para "alimento se perdendo" ("ficando mole", "começando a estragar", "perto de vencer"). Alimento se perdendo vai para **as duas bases**: as cartilhas dizem o que fazer e as receitas dão destino ao alimento. O alerta de frescor (câmera ou validade) vai sempre para as duas.
- **Resposta** (`docs_answer.py`): o LLM recebe os trechos como `[D1]`, `[D2]`… com fonte e página e, se houver, as receitas `[R1]`…. A resposta é **barrada** e troca pela resposta por regras se não citar nenhum trecho, citar um marcador que não existe ou afirmar que um alimento está seguro. A resposta por regras mostra os dois trechos mais relevantes com a página: nunca fica sem fonte.
- **Avaliação** (`make docs-eval`): página certa na busca (30 perguntas), acurácia do roteador (50 perguntas rotuladas em `eval/router_questions.jsonl`), citações válidas, página citada correta, afirmações de segurança e, com LLM, **fidelidade** (um LLM juiz conta quantas afirmações os trechos citados sustentam).
- **Registro:** a avaliação vira candidata `zd-rag-documentos` no MLflow (pesos da busca, nº de trechos, versão e hash do prompt, modelo, hash dos trechos). O portão em `mlops/gates.yaml` exige página certa no top 5 ≥ 0,80, MRR ≥ 0,65, roteador ≥ 0,90, citações válidas ≥ 0,95, página citada correta ≥ 0,70 e zero afirmações de segurança. Voltar atrás é mover a marca `producao` (ADR 0007).
- **LLMOps:** cada pergunta gera uma linha no log de telemetria (`tipo: pergunta`, versão do prompt `resposta-docs-v1`, motivo de ter sido barrada), sem o texto da pergunta. A aba Monitoramento separa explicações de perguntas.

## Consequências
- Roteador explicável e testável, mas não entende paráfrases fora das expressões; erros aparecem no relatório (`router.erros`) e viram regra nova ou pergunta nova no conjunto.
- A fidelidade só é medida com chave da API; sem ela, a avaliação registra as respostas por regras (`respostas_por: regras`), e o portão continua valendo para busca, roteador e citações.
- Mudar o prompt exige subir `PROMPT_VERSION` e registrar uma nova candidata, para comparar com a versão em produção.
- Numeração: o ADR 0008 fica com o PR da câmera (alerta de frescor); a base de documentos passou a ser o ADR 0009.
