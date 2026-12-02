#!/usr/bin/env bash
# End-to-end check: start the API, ask three questions, print the answers.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"

python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --log-level warning &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "${BASE}/health" >/dev/null; then break; fi
  sleep 0.25
done

echo "== GET /health"
curl -s "${BASE}/health" | python -m json.tool --no-ensure-ascii

echo
echo "== POST /ask  (Arabic)"
curl -s -X POST "${BASE}/ask" -H 'Content-Type: application/json' \
  -d '{"question":"ما هي مواعيد عمل العيادة؟"}' | python -m json.tool --no-ensure-ascii

echo
echo "== POST /ask  (English)"
curl -s -X POST "${BASE}/ask" -H 'Content-Type: application/json' \
  -d '{"question":"How long are medical records kept?","top_k":2}' | python -m json.tool --no-ensure-ascii

echo
echo "== POST /ask  (question the corpus cannot answer)"
curl -s -X POST "${BASE}/ask" -H 'Content-Type: application/json' \
  -d '{"question":"ما هي أسعار تذاكر الطيران إلى طوكيو؟"}' | python -m json.tool --no-ensure-ascii
