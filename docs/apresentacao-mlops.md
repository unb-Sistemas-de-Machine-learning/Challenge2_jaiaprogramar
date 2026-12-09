# Roteiro da demonstração de MLOps (cerca de 4 minutos)

Todos os comandos foram executados antes de entrar aqui. Rode a preparação **antes** da apresentação.

## Preparação

```bash
git switch main && git pull && make setup
make status      # os três modelos com versão em produção (senão: docs/versoes-producao.md)
.venv/bin/python -m zerodesperdicio.evaluation retrieval --config docs/exemplos/rag_pior.json --registrar
                 # registra uma candidata pior de propósito (30 s); anote o número da versão
make mlflow-ui   # em outro terminal: http://localhost:5000
make app         # em outro terminal: http://localhost:8501
```

## 1. O que está em produção (30 s)
`make status`. Falar: cada componente que muda tem versão registrada e uma marca `producao`; o app lê a marca.

## 2. O portão recusa uma versão pior (1 min)
```bash
make promote MODEL=zd-rag-receitas VERSION=<a pior> MOTIVO="só similaridade semântica"
```
Esperado: `RECUSADO`, com as razões (recall@10 cai de 0,81 para 0,24). O `make` termina com erro, de propósito.

## 3. Voltar atrás (1 min)
```bash
make rollback MODEL=zd-rag-receitas VERSION=<anterior> MOTIVO="demonstração"
make rollback MODEL=zd-rag-receitas VERSION=<atual> MOTIVO="restaurar"
make rollback MODEL=zd-rag-receitas VERSION=<a pior> MOTIVO="teste"   # é recusado: nunca esteve em produção
tail -3 reports/promocoes.jsonl                                       # quem, quando, por quê
```
"Anterior" é uma versão que já foi produção. Numa máquina recém-restaurada só existe uma: pule os dois primeiros.

## 4. Monitoramento no app (1 min)
Aba **Câmera**: analisar uma foto testada antes e responder "Como o alimento estava de verdade?".
Abrir o app com `?tecnico=1` no fim do endereço (sem isso a aba não aparece). Aba **Monitoramento**: versões em produção, erros apontados, aviso de retreino, respostas do LLM barradas e custo.
Falar: a resposta da pessoa vira dado de treino para `make retrain`, que passa pelo mesmo portão.

## 5. Uma história para contar (30 s)
O classificador inicial indicava F1 de 0,98. Era vazamento. Corrigido, 0,95 em 20 fotos. Em 1.051 fotos, 0,49.
Retreinado, com divisão por foto original: 0,89. A primeira tentativa de retreino deu 0,80 e **o limite não foi baixado**.

## Perguntas prováveis

- **Por que o registro é local?** Equipe pequena, uma máquina por pessoa; `make restaurar` recria as versões. Um servidor MLflow é só trocar `MLFLOW_TRACKING_URI`.
- **O retreino é automático?** Não: o app avisa e uma pessoa roda `make retrain`. O portão decide.
- **E se o LLM alucinar?** Resposta sem citação válida é descartada e entra a explicação por regras; isso é contado no monitoramento.
- **O que a CI faz?** Testes e portão sobre os relatórios versionados. Não retreina.
- **Maior limitação?** "Semi fresco" aparece como "impróprio" na maioria das vezes.

## Se algo falhar
Mostre `docs/versoes-producao.md` e o log de promoções. Sem internet e sem chave de API tudo funciona,
com a explicação por regras (os índices e modelos precisam já estar baixados).
