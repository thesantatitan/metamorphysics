#!/usr/bin/env bash
set -euo pipefail

# Sync current git working tree to an isolated directory on ssh popdesk and optionally run a remote command.
# Usage: ./scripts/popdesk_run.sh <workspace_tag> [remote command...]
TAG="${1:?Usage: $0 <workspace_tag> [remote_cmd...]}"
shift || true

REMOTE_DIR="metamorphysics-mmp/work/${TAG}"
REPO_ROOT="$(git rev-parse --show-toplevel)"

ssh popdesk "mkdir -p ~/${REMOTE_DIR}"
rsync -az --delete \
  --exclude '.git' \
  --exclude 'build' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.artifacts' \
  "${REPO_ROOT}/" "popdesk:~/${REMOTE_DIR}/"

if [ "$#" -gt 0 ]; then
  ssh popdesk "export PATH=\$HOME/.local/bin:/usr/local/cuda-12.3/bin:\$PATH; export CUDA_HOME=/usr/local/cuda-12.3; export CUDACXX=/usr/local/cuda-12.3/bin/nvcc; cd ~/${REMOTE_DIR} && $*"
fi
