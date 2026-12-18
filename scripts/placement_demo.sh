#!/usr/bin/env bash
# placement_demo.sh -- a short placement comparison on one GPU, with its figure.
#
#   bash scripts/placement_demo.sh run     # measure the four placements (GPU)
#   bash scripts/placement_demo.sh watch   # redraw the figure every 10 s while `run` is going
#   bash scripts/placement_demo.sh plot    # draw the figure once and print the overhead table
#   bash scripts/placement_demo.sh rows    # print the logged rows as a table
#   bash scripts/placement_demo.sh clean   # delete the demo's rows
#
# `run` takes N prompts from SPEED-Bench at 16K context and, for each placement, measures
# all_gpu and copy_prefetch with LAYERS of the 36 layers' KV kept on the GPU (18 = half
# offloaded; LAYERS="18 27 9" adds a quarter and three quarters, for curves), in ordinary
# (block size 1) and speculative (block size 16) decoding. Each placement runs in its own
# process and writes results/placement_demo_<placement>_r<layers>.jsonl when it finishes (rows of the
# placement in progress are in <file>.part). A finished placement is skipped, so after an
# interruption `run` redoes only the placement that was cut off and the ones after it.
#
# Settings, as environment variables: N=1  LAYERS=18  SLOTS=2  BLOCKS=1,16
#   MODES="first interleaved rotate_writeback rotate_fullcopy"  OUT=/tmp/demo
# The figure's link bound needs results/linkbench_*.csv (python -m experiments.linkbench).
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-1}
LAYERS=${LAYERS:-18}
SLOTS=${SLOTS:-2}
BLOCKS=${BLOCKS:-1,16}
MODES=${MODES:-"first interleaved rotate_writeback rotate_fullcopy"}
OUT=${OUT:-/tmp/demo}
ROWS="results/placement_demo_*.jsonl*"

[[ -x .venv/bin/python ]] && source .venv/bin/activate

figure() {
  local link=()
  compgen -G "results/linkbench_*.csv" >/dev/null && link=(--linkbench "results/linkbench_*.csv")
  python -m analysis.fig_placement --runs "$ROWS" --num-slots "$SLOTS" --out "$OUT" ${link[@]+"${link[@]}"} "$@"
}

case "${1:-}" in
  run)
    for LAYER in $LAYERS; do
    for mode in $MODES; do
      out="results/placement_demo_${mode}_r$LAYER.jsonl"
      [[ $LAYER == 18 && -s "results/placement_demo_$mode.jsonl" ]] && out="results/placement_demo_$mode.jsonl"
      if [[ -s "$out" ]]; then echo "== $mode: $out has rows, skipping (clean to rerun)"; continue; fi
      rm -f "$out.part"
      echo "== $mode: $N prompt(s), $LAYER of 36 layers on the GPU, $SLOTS buffers, block sizes $BLOCKS"
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_arms \
        --dataset speed:throughput_16k --max-samples "$N" --max-new-tokens 256 \
        --arms all_gpu,copy_prefetch --prealloc --block-sizes "$BLOCKS" \
        --resident-mode "$mode" --resident-layers "$LAYER" --num-slots "$SLOTS" --out "$out.part"
      mv "$out.part" "$out"
    done
    done
    figure ;;
  watch) figure --watch 10 ;;
  plot)  figure ;;
  rows)
    python - <<'EOF'
import glob
import pandas as pd
files = sorted(glob.glob("results/placement_demo_*.jsonl*"))
if not files:
    raise SystemExit("no rows yet")
d = pd.concat(pd.read_json(f, lines=True) for f in files)
cols = ["arm", "resident_mode", "block_size", "prompt_tokens", "tpot_ms", "mean_accept",
        "h2d_mb_per_step", "d2h_mb_per_step", "offload_fraction", "matches_hbm"]
print(d.reindex(columns=cols).round(2).to_string(index=False))
EOF
    ;;
  clean) rm -fv $ROWS ;;
  *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
