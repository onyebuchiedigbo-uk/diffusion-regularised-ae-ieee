#!/usr/bin/env bash
# Entrypoint for one DGX / Run:AI training job.
# Usage inside the container:
#   bash runai/job.sh --config configs/cifar10.yaml --set run_name=cifar10_proposed seed=0
# Re-submitting the same command after pre-emption resumes from runs/<name>/seed<k>/last.ckpt.
set -euo pipefail

PERSIST=${PERSIST:-/home/local/data/vincent}
REPO=${REPO:-$PERSIST/drae/diffusion-regularised-ae-ieee}
ENV_PATH=${ENV_PATH:-$PERSIST/drae/env}

source /opt/conda/etc/profile.d/conda.sh
conda activate "$ENV_PATH"
cd "$REPO"

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

mkdir -p "$PERSIST/drae/logs"
python -m drae.train "$@" --set data_dir="$PERSIST/drae/data" out_root="$PERSIST/drae/runs" 2>&1 \
  | tee -a "$PERSIST/drae/logs/$(date +%Y%m%d_%H%M%S)_$$.log"
