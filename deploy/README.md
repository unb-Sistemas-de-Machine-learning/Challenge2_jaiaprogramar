# Publicação

Uma VM Linux com Docker (hoje no Azure, 4 GB) roda o app atrás do Caddy, que cuida do HTTPS.
A câmera só funciona em HTTPS. O MLflow UI não é publicado, porque não tem senha.

## Publicar

Com os dados prontos nesta máquina (veja `docs/versoes-producao.md`):

```bash
HOST=<nome público da VM> REF=main scripts/publica_azure.sh
```

`REF` é um branch ou uma tag que já esteja no GitHub. O acesso usa a chave SSH de `CHAVE`.

## Voltar atrás

Antes de publicar uma mudança grande, marque na VM a imagem que está funcionando:

```bash
docker tag zerodesperdicio:latest zerodesperdicio:interface-antiga
```

Para voltar a ela, na VM, sem reconstruir:

```bash
cd ~/zerodesperdicio
docker tag zerodesperdicio:interface-antiga zerodesperdicio:latest
DOMINIO=<nome público> ZD_DIR=$PWD docker compose -f deploy/docker-compose.yml up -d --no-build
```

A imagem `interface-antiga` é a de 08/12/2026 (commit `f743df7`), com a interface anterior.
A despensa, o registro de modelos e as correções ficam em volumes e não mudam ao trocar de imagem.

## O que quem acessa precisa saber

A despensa é uma só, compartilhada por todos que abrem o endereço. Quem responde à correção da
câmera tem a foto guardada no servidor. Nenhuma chave de LLM é enviada: as explicações são por regras.
`?tecnico=1` no fim do endereço mostra as telas técnicas; não é controle de acesso.
