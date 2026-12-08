# Roteiro do projeto

Entrega final: **07/12/2026** (aplicação, relatório e apresentação). Este arquivo é atualizado a cada etapa concluída.

## Equipe e papéis

Papéis segundo Kreuzberger, Kühl e Hirschl (2023). Em equipe pequena, cada pessoa acumula papéis.

| Pessoa | Papel | Foco |
|---|---|---|
| Ricardo | Arquiteto (R2) + engenharia de software (R5) | arquitetura, agentes, integração do app |
| Pedro | Engenheiro de ML / MLOps (R6, R7), com frente de LLMOps | MLflow, registro de versões, portões, DVC, CI, monitoramento |
| Eduardo | Engenheiro de dados (R4) | ingestão e versionamento de imagens e documentos |
| Vitor | Cientista de dados (R3) — visão | classificador de frescor, leitura de validade |
| Gabriel | Cientista de dados (R3) — RAG e LLM | base de documentos, roteador, avaliação de fidelidade |

## Concluído

- [x] **v0.1 (11/11):** pipeline de dados do Wikilivros (2.088 receitas), normalização de ingredientes, despensa com validade, recuperação híbrida, ranking determinístico, agentes Despensa/Restrições/Receitas/Explicação, interface Streamlit, avaliação de recuperação, ADRs 0001–0003.

## Semana 4 — até 22/11: câmera e visão

- [x] Diagrama da arquitetura atualizado (Ricardo) — `docs/images/arquitetura-zerodesperdicio.jpeg`
- [x] Tela da câmera com dois modos e agente de Visão no orquestrador (Ricardo) — ADR 0004
- [x] Base de frescor baixada, licença conferida na fonte em 08/12, versionada no DVC (Eduardo)
- [x] Linha de base zero-shot e primeiro classificador treinado (Vitor) — ADR 0005
- [x] PDFs divididos em trechos com página, busca híbrida e 30 perguntas de avaliação (Gabriel) — ADRs 0006 e 0009
- [x] Registro, marca `producao`, portão, volta atrás e pipeline DVC (Pedro) — ADR 0007

## Semana 5 — 23 a 29/11: integração completa

- [x] Alerta de frescor aumenta a prioridade na despensa (Ricardo) — ADR 0008
- [~] Data lida pela câmera preenche o item: tela de confirmação e regras de leitura prontas; falta ligar o motor de OCR escolhido pelo Vitor (Ricardo + Vitor)
- [x] Busca de conservação (base 2) a partir do alerta: atalho na aba Perguntas (Ricardo + Gabriel) — ADR 0010
- [ ] Protótipo no Figma das telas principais (Ricardo)
- [x] Ingestão dos PDFs com manifesto: fonte, licença, data de download e hash (Eduardo + Gabriel) — `docs/datasets/docs-sources.md`
- [~] Mutirão de fotos de embalagens: **situação a confirmar com Vitor**. A avaliação do classificador menciona 79 imagens em `data/freshness_samples/`, cuja origem/licença ainda precisa ser auditada (`docs/datasets/freshness-sources.md`); elas não comprovam, por si, a existência de fotos de embalagens nem uma avaliação de OCR. Confirmar também o registro das 12 fotos citado no ADR do OCR antes de fechar a limitação no relatório (Eduardo + todos)
- [~] Classificador melhorado com a base AgriFreshNET e testado em 79 amostras externas (origem não registrada; fotos do grupo não foram feitas); 3 classes disponível como opção (`make retrain CLASSES=3`), não adotada; comparação de motores de OCR feita no PR #12 (Vitor)
- [x] Roteador entre as duas bases, resposta com citação de página, avaliação (roteador, citações, fidelidade) e registro `zd-rag-documentos` no MLflow (Gabriel) — ADR 0010
- [x] CI com portão de métricas; LLMOps (versão do prompt, log de chamadas, tokens); monitoramento e gatilho de retreino; Docker (Pedro)

## Semana 6 — 30/11 a 06/12: testes e relatório

- [ ] Teste com usuários (2 pessoas por integrante) — roteiro e planilha em `docs/teste-usuarios.md`
- [~] Avaliação final e versões congeladas em `docs/versoes-producao.md`, roteiro em `docs/apresentacao-mlops.md`; falta avaliar o `zd-explicacao` com chave de API (Pedro)
- [~] Relatório: rascunhos em `docs/relatorio/` para cada autor revisar; roteiro da apresentação em `docs/apresentacao.md`; falta ensaiar

## Combinados

- Uma branch por tarefa e Pull Request revisado por uma pessoa antes de entrar na `main`.
- Decisão importante vira ADR em `docs/adr`.
- Chaves de API ficam no `.env`, nunca no git. Dados e modelos grandes vão pelo DVC.
