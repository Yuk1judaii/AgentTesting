#!/bin/bash
set -euo pipefail

# Use Docker as the container runtime (podman support was removed in #130).
if ! command -v docker >/dev/null 2>&1; then
    echo "Error: Docker not found." >&2
    exit 1
fi
CONTAINER_CMD="docker"

# Build OpenCode CLI container image (inline — no external Dockerfile needed)
$CONTAINER_CMD build -t exgentic-opencode:dev -f - . <<'DOCKERFILE'
FROM registry.access.redhat.com/ubi9/nodejs-24
RUN npm install -g opencode-ai@latest
WORKDIR /work
CMD ["opencode","--help"]
DOCKERFILE

echo "OpenCode Agent setup complete (using $CONTAINER_CMD)"

