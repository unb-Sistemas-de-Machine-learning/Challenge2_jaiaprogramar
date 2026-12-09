#!/usr/bin/env bash
# Publica o app numa VM Linux com Docker. A imagem é construída na própria VM a partir do git;
# daqui vão só os índices e o modelo (gerados pelo `dvc pull` e pelos índices). Nenhuma chave é enviada.
# Publica o que está no GitHub (REF = branch ou tag), não o que está só nesta máquina. Veja deploy/README.md.
# Uso: HOST=app.regiao.cloudapp.azure.com CHAVE=~/.ssh/chave USUARIO=vof scripts/publica_azure.sh
set -euo pipefail
: "${HOST:?informe HOST (o nome público da máquina)}"
CHAVE="${CHAVE:-$HOME/.ssh/vof_azure}"
USUARIO="${USUARIO:-vof}"
REF="${REF:-main}"
REPO="${REPO:-https://github.com/unb-Sistemas-de-Machine-learning/Challenge2_jaiaprogramar.git}"
cd "$(dirname "$0")/.."

# shellcheck disable=SC2086
remoto() { ssh -i "$CHAVE" ${SSH_EXTRA:-} "$USUARIO@$HOST" "$@"; }

for f in data/processed/recipes.jsonl data/processed/docs_chunks.jsonl data/index/index_manifest.json \
         data/index_docs/docs_index_manifest.json models/frescor/classificador.joblib; do
  [ -f "$f" ] || { echo "falta $f: veja docs/versoes-producao.md" >&2; exit 1; }
done

DIR="$(remoto 'echo $HOME')/zerodesperdicio"
echo "== código ($REF) em $DIR"
remoto "if [ -d '$DIR/.git' ]; then git -C '$DIR' fetch -q origin; else git clone -q '$REPO' '$DIR'; fi
        git -C '$DIR' checkout -qf '$REF' || exit 1
        if git -C '$DIR' symbolic-ref -q HEAD >/dev/null; then git -C '$DIR' pull -q --ff-only || exit 1; fi
        git -C '$DIR' log --oneline -1"
tar -czf - data/processed data/index data/index_docs models/frescor \
  | remoto "tar -C '$DIR' -xzf -"

DC="cd '$DIR' && DOMINIO='$HOST' ZD_DIR='$DIR' docker compose -f deploy/docker-compose.yml"
echo "== imagem"
remoto "mkdir -p '$DIR/mlruns' && $DC build -q app"
echo "== versões em produção (passam pelo portão)"
remoto "$DC run --rm -T app .venv/bin/python -m zerodesperdicio.mlops restaurar --por deploy"
echo "== modelos de embeddings (baixados uma vez, para o primeiro visitante não esperar)"
remoto "$DC run --rm -T app .venv/bin/python -c '
from zerodesperdicio.index import FastEmbedder
from zerodesperdicio.vision.clip_zero_shot import CLIPZeroShotClassifier
FastEmbedder()
CLIPZeroShotClassifier()._load_models()
print(\"ok\")'"
echo "== serviço"
remoto "$DC up -d"
echo "https://$HOST"
