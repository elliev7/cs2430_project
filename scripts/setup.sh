#!/usr/bin/env bash
# setup.sh -- one-time setup on a fresh GPU machine (~10 min, mostly downloads).
# Target: AWS g6e.2xlarge (1x L40S 48 GB), "Deep Learning Base OSS Nvidia Driver
# GPU AMI (Ubuntu 24.04)", 150 GB disk. Any single 40-80 GB NVIDIA GPU works.
#
#   bash scripts/setup.sh
#
# Creates .venv/, clones DFlash at the pinned commit into .deps/dflash, installs
# the pinned stack (torch 2.13, transformers 5.15), and pre-downloads both models
# so download problems show up now rather than in the middle of a sweep.
set -euo pipefail
cd "$(dirname "$0")/.."

DFLASH_COMMIT=07ebd93   # the commit the report cites; do not change mid-project

command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found (wrong AMI or a non-GPU instance?)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv 2>/dev/null || {
    SUDO=""; [[ $EUID -eq 0 ]] || SUDO=sudo   # container rentals log in as root and have no sudo
    $SUDO apt-get update -y && $SUDO apt-get install -y python3-venv
    python3 -m venv .venv
  }
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q -U pip

if [[ ! -d .deps/dflash ]]; then
  git clone -q https://github.com/z-lab/dflash.git .deps/dflash
fi
git -C .deps/dflash fetch -q origin || true
git -C .deps/dflash checkout -q "$DFLASH_COMMIT"
pip install -q -e ".deps/dflash[local]"          # torch, transformers, datasets (pinned by DFlash)
pip install -q pandas matplotlib tabulate         # analyze.py
pip install -q ninja                              # builds the zero-copy extension (kvoffload/hostmem.py)

if ! command -v nvcc >/dev/null && [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  echo "WARNING: nvcc not found. The zerocopy arm and tests.test_kvoffload need the CUDA compiler;"
  echo "         all_gpu and the copy arms run without it. If a toolkit is installed, set CUDA_HOME to it."
fi

python - <<'EOF'
import torch, transformers
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}")
if not torch.cuda.is_available():
    raise SystemExit(
        "ERROR: torch cannot see the GPU. Usually the driver is older than this torch wheel's CUDA.\n"
        "Compare the 'CUDA Version' in nvidia-smi with the one printed above, then reinstall torch 2.13.0\n"
        "from the matching cuXXX index listed at https://pytorch.org/get-started/locally/")
print("GPU:", torch.cuda.get_device_name(0))
EOF

echo "Downloading models (~18 GB) ..."
python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16"):
    print(" ", repo, "->", snapshot_download(repo))
EOF
echo "Caching SPEED-Bench splits ..."
python -m experiments.check_speed   # expect 905 / 808 / 787 usable rows for 2k / 8k / 16k

echo
echo "Setup done. Next:  tmux new -s run   then   bash scripts/run_all.sh"
