#!/usr/bin/env bash
# The requests shown in the video, in order. Service must be running on :8000.
# Usage: ./scripts/demo.sh [corpus-file]   (default data/acme_corpus.json)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-http://localhost:8000}
CORPUS=${1:-data/acme_corpus.json}
Q_NORMAL='{"question": "What do reviewers say about Asana'"'"'s pricing compared to Trello?"}'
Q_OFFTOPIC='{"question": "What is the capital of France?"}'

post() { curl -s -X POST "$BASE$1" -H 'Content-Type: application/json' -d "$2" | python3 -m json.tool; }
step() { echo; echo "=== $* ==="; read -r -p "(press Enter) " _; }

step "1. Health"
curl -s "$BASE/health" | python3 -m json.tool

step "2a. Ingest corpus for tenant acme"
post /tenants/acme/ingest "@$CORPUS"
sleep 8   # Pinecone stats are eventually consistent
curl -s "$BASE/tenants/acme/stats" | python3 -m json.tool

step "2b. Ingest the SAME corpus again (count must not grow)"
post /tenants/acme/ingest "@$CORPUS"
sleep 8
curl -s "$BASE/tenants/acme/stats" | python3 -m json.tool

step "3. Ask - normal question (acme)"
post /tenants/acme/ask "$Q_NORMAL"

step "4. Ask - off-topic question (acme)"
post /tenants/acme/ask "$Q_OFFTOPIC"

step "5. Ask - same normal question as tenant globex"
post /tenants/globex/ask "$Q_NORMAL"

step "Bonus: unreachable URL -> clear error"
post /tenants/acme/ingest '{"documents":[{"url":"https://does-not-exist.invalid/x","brand":"Asana"}]}'
