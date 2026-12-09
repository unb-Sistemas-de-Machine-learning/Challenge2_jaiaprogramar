# ADR 0012 — Interface mobile-first: barra inferior, início em prateleiras e modo avançado

**Status:** Proposto · 08/12/2026

## Contexto
A interface Streamlit tinha seis abas no topo (a lista estourava a tela do celular), título grande, formulário no começo da despensa e uma barra lateral escondida no celular. As funções do app não mudam nesta rodada: só a **disposição** e a **aparência**. Paleta: só verde e branco claro (`#1E4D32` verde-escuro, `#2E6B47` verde, `#F3F7F3` fundo, `#FCFEFC` papel). Uma versão anterior usava ameixa, amora, coral, damasco e creme.

## Decisão
1. **Navegação por estado, não por `st.tabs`.** A seção ativa fica em `st.session_state.secao`. Uma barra fixa embaixo (Início, Despensa, Perguntas, Câmera) troca a seção. `st.tabs` não troca de aba por código, e o botão de um "Início" precisa levar a pessoa a outra seção. Só a seção ativa roda, o que também alivia o celular.
2. **Início em grade.** Blocos simples, um por seção, no lugar de um menu de lista.
3. **Modo avançado desligado por padrão.** LLM × RAG, Dados e métricas e Monitoramento só aparecem depois de ligar o modo avançado (em *Ajustes* ou no pote "Modo avançado" do Início). O conteúdo dessas seções não muda.
4. **Ajustes num popover** no topo (nº de sugestões, itens básicos, modo avançado, estado do sistema). A barra lateral deixa de existir.
5. **Minimalismo: verde e branco claro.** Fundo `#F3F7F3`, texto verde-escuro, cartões `#FCFEFC`, linhas de 1px, sem sombra e sem degradê. O verde `#2E6B47` aparece só na faixa do título e na barra dos itens urgentes, igual em todas as seções.
6. **Estilo por chaves de container** (`st.container(key=...)` gera a classe `.st-key-...`) e por `data-testid`/`role` do Streamlit 1.67 (o do `uv.lock`). Nada de classes `st-emotion-cache-*`.

## Contraste medido (WCAG, razão de luminância)
| Texto sobre fundo | Razão | Uso |
| --- | --- | --- |
| verde-escuro sobre fundo | 8,97 | texto padrão |
| verde-escuro sobre papel | 9,58 | texto em cartões e campos |
| papel sobre verde-escuro | 9,58 | botão principal, seção ativa da barra |
| papel sobre verde | 6,26 | título da faixa |

Todos passam de 4,5, então não há restrição de uso por par de cores.

## Consequências
- O CSS depende de `data-testid` e `role` do Streamlit. Uma versão nova pode quebrar a barra inferior; por isso o teste de interface roda no CI e o `uv.lock` fixa a 1.67.
- O tema é só claro (`base = "light"`): a paleta não tem variante escura.
- Os testes que liam a aba "Dados" passam a abrir a seção antes (modo avançado ligado). O teste "câmera desenhada antes da lista" perde o sentido, porque as duas seções nunca aparecem na mesma execução; no lugar entra um teste de que o item salvo pela Câmera aparece na Despensa ao abrir (a lista vive em `st.session_state.pantry`).
- Fonte: pilha de sistema (sem baixar fonte da web, para manter o app sem chamadas externas).
