#!/usr/bin/env bash
# Test du rendu de l'avatar sur une machine SANS GPU :
#   - voix : Kyutai Pocket TTS sur le CPU (port 8001)
#   - réponses : LLM défini dans .env (ex. xAI Grok : LLM_URL / LLM_API_KEY)
#   - pas de micro (le STT Kyutai a besoin du GPU) : utiliser la saisie texte
# Prérequis : uv (https://docs.astral.sh/uv/). Puis ouvrir http://localhost:8080
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || uv venv -q
uv pip install -q -r requirements-dev.txt

PORT_TTS="${PORT_TTS:-8001}"
echo "Démarrage de Pocket TTS (premier lancement : téléchargement ~300 Mo)..."
uvx --index https://download.pytorch.org/whl/cpu pocket-tts@4.0.1 serve \
    --language french --host 127.0.0.1 --port "$PORT_TTS" > /tmp/pocket-tts.log 2>&1 &
TTS_PID=$!
trap 'kill $TTS_PID 2>/dev/null' EXIT
until curl -fs "http://127.0.0.1:$PORT_TTS/health" >/dev/null; do
    kill -0 $TTS_PID 2>/dev/null || { echo "Pocket TTS n'a pas démarré :"; tail -20 /tmp/pocket-tts.log; exit 1; }
    sleep 1
done

MOCK="${MOCK:-stt}" POCKET_TTS_URL="http://127.0.0.1:$PORT_TTS" HTTPS_PORT="${HTTPS_PORT:-0}" \
    .venv/bin/python -m avatar.app
