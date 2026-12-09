# 2. Arquitetura

*Rascunho para revisão de Ricardo.*

![Arquitetura](../images/arquitetura-zerodesperdicio.jpeg)

Aplicação Streamlit sobre um orquestrador de agentes. Cada agente registra o que fez num rastro visível na tela no modo técnico (`?tecnico=1`); para quem usa o app, a tela mostra só o resultado.

| Agente | Responsabilidade | Decide por |
|---|---|---|
| Despensa | validade e urgência | regras |
| Restrições | alergias e grupos de alimentos | regras |
| Receitas | recuperação híbrida e ranking | índice vetorial + regras |
| Explicação | justificativa com citação `[R#]` | LLM, validado; senão regras |
| Roteador | escolhe receitas, documentos ou os dois | regras |
| Documentos e Resposta | trechos com página; resposta `[D#]` | busca híbrida; LLM validado |
| Visão | aparência de frutas e hortaliças | classificador |

Decisões principais (em `docs/adr/`): recuperação híbrida com ONNX, sem PyTorch (0001); regras decidem e o LLM
explica (0002); câmera com dois usos (0004); alerta de frescor age pela data (0008); roteador por regras (0010).

Telas em `docs/telas/`, capturadas do app em execução.

> A completar: o protótipo no Figma, se o professor exigir.
