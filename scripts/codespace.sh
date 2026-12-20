#!/usr/bin/env bash
# Builds the FitVerse image and runs it on port 8000. Safe to run again: it rebuilds only what
# changed and replaces the running app; data stays in the fitverse-data volume.
# Used by .devcontainer (GitHub Codespaces); works on any machine with Docker.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Building FitVerse (the first time takes about 10 minutes) =="
docker build -t fitverse .

echo "== Starting FitVerse =="
docker rm -f fitverse >/dev/null 2>&1 || true
docker run -d --name fitverse --restart unless-stopped -p 8000:8000 -v fitverse-data:/data fitverse >/dev/null

for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    if [ -n "${CODESPACE_NAME:-}" ]; then
      url="https://${CODESPACE_NAME}-8000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"
    else
      url="http://localhost:8000"
    fi
    echo
    echo "FitVerse is ready: $url"
    echo "The garment catalogue renders in the background for the first 20-40 minutes."
    echo "Logs: docker logs -f fitverse"
    exit 0
  fi
  sleep 2
done
echo "FitVerse did not start. Last log lines:" >&2
docker logs --tail 50 fitverse >&2
exit 1
