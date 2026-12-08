# ADR 0008 — Alerta de frescor sobe a prioridade na despensa e a data lida é sempre confirmada

**Status:** Proposto · 05/12/2026

## Contexto
O ADR 0004 definiu a câmera com dois usos, mas não disse como o resultado da foto muda a despensa. A urgência de cada item já vem só da data (`pantry.urgency`) e itens vencidos ficam fora das sugestões (ADR 0002). O classificador (ADR 0005) devolve três estados: `fresco`, `consumir_urgente` e `improprio_para_consumo`.

## Decisão
- **A foto só antecipa, nunca estende.** Para item novo, entra com a data estimada pelo Agente de Visão (1 dia se urgente, 5 se fresco). Para item que já existe, a foto de "consumir urgente" antecipa a data; a de "fresco" não muda nada. Assim a urgência continua vindo de uma data, sem criar um segundo mecanismo de prioridade.
- **Impróprio não entra na despensa.** A tela mostra o alerta e oferece só registrar o descarte.
- **O item guarda a origem do alerta** (`PantryItem.alerta`, ex.: "foto: consumir urgente"), visível na lista, para a pessoa saber por que a data é aquela.
- **A data estimada pela foto não é validade impressa** e a tela diz isso. O app nunca afirma que o alimento é seguro.
- **Validade lida da embalagem:** OCR devolve texto; `validade.py` (regras fixas) separa validade, fabricação e lote e só *sugere*. A pessoa confere e confirma num formulário antes de salvar; sem motor de OCR instalado, a mesma tela aceita a data digitada.
- **Orquestrador:** `Orchestrator.analisar_foto` chama o Agente de Visão e devolve o rastro, como os demais agentes.

## Consequências
- Nenhuma mudança no ranking: o alerta de frescor age pela data.
- Arquivos de despensa antigos continuam válidos (campo `alerta` opcional).
- A leitura da validade depende do motor de OCR escolhido pela comparação do Vitor; até lá a tela funciona com digitação.
- Ainda não há busca na base de cartilhas (ADR 0006) a partir do alerta; depende do roteador.
