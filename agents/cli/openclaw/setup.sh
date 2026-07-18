#!/bin/bash
set -euo pipefail

# Use Docker as the container runtime (podman support was removed in #130).
if ! command -v docker >/dev/null 2>&1; then
    echo "Error: Docker not found." >&2
    exit 1
fi
CONTAINER_CMD="docker"

# Build OpenClaw CLI container image (inline — no external Dockerfile needed)
$CONTAINER_CMD build -t exgentic-openclaw:dev - <<'DOCKERFILE'
FROM registry.access.redhat.com/ubi9/nodejs-24
RUN npm install -g openclaw@2026.7.1-2 \
    && openclaw --version
WORKDIR /work
CMD ["openclaw","--help"]
DOCKERFILE

echo "OpenClaw Agent setup complete (using $CONTAINER_CMD)"

