#!/usr/bin/env bash
# runpod_measure.sh -- one-shot on a RunPod L40S pod: environment matching setup.sh
# (DFlash pinned commit, its pinned torch/transformers), models, correctness test, then
# the per-layer attention measurement (measure_layers.py) for 8K and 16K and the
# zero-copy simulation on the measured inputs.
#
#   bash scripts/runpod_measure.sh 2>&1 | tee runpod_measure.log
#
# Expects to run from a copy of the repo (zero-copy branch) in the pod. ~25 min:
# ~10 min installs + model download, ~2 min test, ~8 min measurements.
set -euo pipefail
cd "$(dirname "$0")/.."

DFLASH_COMMIT=07ebd93   # same pin as setup.sh
export HF_HOME="${HF_HOME:-/workspace/hf}"   # persistent volume on RunPod
export TOKENIZERS_PARALLELISM=false

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "L40S" || {
  echo "WARNING: not an L40S; c_attn must come from the same GPU type as midterm_*.jsonl (L40S)"; }

echo "== DFlash @ $DFLASH_COMMIT and the pinned stack"
mkdir -p .deps
[[ -d .deps/dflash ]] || git clone -q https://github.com/z-lab/dflash.git .deps/dflash
git -C .deps/dflash fetch -q origin || true
git -C .deps/dflash checkout -q "$DFLASH_COMMIT"
python -m pip install -q -U pip
python -m pip install -q -e ".deps/dflash[local]"
python -m pip install -q pandas matplotlib tabulate pytest
python - <<'EOF'
import torch, transformers
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}")
assert torch.cuda.is_available(), "torch cannot see the GPU"
print("GPU:", torch.cuda.get_device_name(0))
EOF

echo "== models (~18 GB) and SPEED-Bench"
python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16"):
    print(" ", repo, "->", snapshot_download(repo))
EOF
python -m experiments.check_speed

echo "== correctness test (must pass)"
python -m tests.test_kvoffload

echo "== simulator tests (CPU)"
python -m pytest -q tests/test_simulate.py

echo "== per-layer attention timing"
for k in 8k 16k; do
  rm -f "results/layer_times_$k.jsonl"
  python -m experiments.measure_layers --dataset "speed:throughput_$k" --max-samples 6 --block-sizes 1,16 \
      --out "results/layer_times_$k.jsonl"
done

echo "== zero-copy simulation on measured inputs"
python -m analysis.simulate --runs results/l40s/midterm_8k.jsonl  --layer-times results/layer_times_8k.jsonl  --out figures/figs_zc_8k
python -m analysis.simulate --runs results/l40s/midterm_16k.jsonl --layer-times results/layer_times_16k.jsonl --out figures/figs_zc_16k

echo "== done"
ls -la results/layer_times_*.jsonl figures/figs_zc_8k figures/figs_zc_16k
