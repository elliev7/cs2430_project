#!/usr/bin/env bash
# run_all.sh -- every midterm experiment, in order, on one GPU. Run setup.sh first.
#
#   tmux new -s run              # so the run survives an SSH disconnect
#   bash scripts/run_all.sh              # all default stages (a few hours; see README)
#   bash scripts/run_all.sh sweep analyze   # only the stages you name
#   PUSH=1 bash scripts/run_all.sh       # also git commit + push results after each stage
#
# Finished stages are skipped on a re-run, so after a crash just run it again.
# To redo one stage:  rm results/.done/<stage>
# Everything printed is also saved to logs/run_all_<time>.log.
#
# Knobs (environment variables), defaults sized to finish in one sitting:
#   CTXS="2k 8k 16k"  N_ARMS=8  N_SWEEP=6  N_ABL=4  NEW_TOK=256
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

CTXS=${CTXS:-"2k 8k 16k"}
N_ARMS=${N_ARMS:-8}       # prompts per context for the four-arm comparison
N_SWEEP=${N_SWEEP:-6}     # prompts per context for the offload-fraction sweep (Fig. 1)
N_ABL=${N_ABL:-4}         # prompts for the slot / phase-prefetch ablation
NEW_TOK=${NEW_TOK:-256}   # new tokens per prompt (the report says 256)
RESIDENT=${RESIDENT:-"0,9,18,27"}   # R = layers kept in HBM (Qwen3-8B has 36)
PUSH=${PUSH:-0}

DEFAULT_STAGES="env test linkbench pilot repro arms sweep ablate analyze"
STAGES=${*:-$DEFAULT_STAGES}

mkdir -p results/.done results/pilot logs figures
LOG=logs/run_all_$(date +%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1

RUN="python -m experiments.run_arms --max-new-tokens $NEW_TOK"

# ---------------------------------------------------------------- stages ----

stage_env() {      # hardware + software versions for the report's Setup paragraph
  local f=results/env_$(hostname -s).txt   # per machine, so two instances never conflict
  { date; echo; nvidia-smi; echo; nvidia-smi -q | grep -iE "link (gen|width)" -A2 || true
    echo; lscpu | head -20; echo; free -g; echo
    echo "cs2430 commit: $(git rev-parse --short HEAD)"
    echo "dflash commit: $(git -C .deps/dflash rev-parse --short HEAD)"; echo
    pip freeze | grep -iE "^(torch|transformers|datasets|dflash|numpy)" ; } > "$f"
  cat "$f"
}

stage_test() {     # must pass before any real run
  python -m tests.test_kvoffload
}

stage_linkbench() {  # report: "Link characterization" (~2 min)
  python -m experiments.linkbench
}

stage_pilot() {    # 2 prompts at 16k through every arm: catches crashes/OOM and gives timings
  local out=results/pilot/pilot_16k.jsonl
  rm -f "$out"
  $RUN --dataset speed:throughput_16k --max-samples 2 \
       --arms all_gpu,hf_roundtrip_copy,copy_on_demand,copy_prefetch --block-sizes 1,16 --out "$out"
  python - "$out" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
total = sum(r["wall_s"] for r in rows)
print(f"\npilot: {len(rows)} runs, {total / 60:.1f} min of generation")
print("upper bound for the default stages (~430 runs): "
      f"~{total / len(rows) * 430 / 3600:.1f} h (2k/8k runs are faster than these 16k ones)")
bad = [r for r in rows if r["matches_hbm"] is False]
if bad:
    print(f"WARNING: {len(bad)} offloaded runs emitted different tokens than HBM-only:")
    for r in bad:
        print("   ", r["arm"], "block", r["block_size"], "prompt", r["prompt_idx"])
    print("Continuing, but tell the team: the report claims identical outputs.")
else:
    print("all offloaded runs match HBM-only token for token")
EOF
}

stage_repro() {    # report: "Baseline reproduction" -- AR (block 1) vs DFlash (block 16), HBM only
  rm -f results/repro_gsm8k.jsonl
  $RUN --dataset gsm8k --max-samples 16 --arms all_gpu --block-sizes 1,16 \
       --out results/repro_gsm8k.jsonl
}

stage_arms() {     # full offload (R=0), all four arms, AR and spec, each context
  for c in $CTXS; do
    rm -f "results/arms_$c.jsonl"
    $RUN --dataset "speed:throughput_$c" --max-samples "$N_ARMS" \
         --arms all_gpu,hf_roundtrip_copy,copy_on_demand,copy_prefetch --block-sizes 1,16 --out "results/arms_$c.jsonl"
  done
}

stage_sweep() {    # Fig. 1 (fig3_breakeven.png): sweep resident layers R -> offload fraction
  for c in $CTXS; do
    rm -f "results/sweep_$c.jsonl"
    $RUN --dataset "speed:throughput_$c" --max-samples "$N_SWEEP" \
         --arms all_gpu,copy_prefetch --resident-layers "$RESIDENT" --block-sizes 1,16 \
         --out "results/sweep_$c.jsonl"
  done
}

stage_ablate() {   # does layer-ahead (slots) and phase-aware prefetch actually help? 16k, spec only
  rm -f results/ablate_16k.jsonl
  $RUN --dataset speed:throughput_16k --max-samples "$N_ABL" \
       --arms all_gpu,copy_prefetch --num-slots 1,2,3 --phase-prefetch 0,1 --block-sizes 16 \
       --out results/ablate_16k.jsonl
}

stage_nsys() {     # optional, not in the default list: one Nsight Systems trace showing overlap
  command -v nsys >/dev/null || { echo "nsys not installed; skipping (apt install nsight-systems-cli)"; return; }
  nsys profile -o results/pilot/nsys_16k --force-overwrite true --trace cuda,nvtx \
    python -m experiments.run_arms --dataset speed:throughput_16k --max-samples 1 --arms copy_prefetch \
      --block-sizes 16 --max-new-tokens 64 --out results/pilot/nsys.jsonl
  echo "copy results/pilot/nsys_16k.nsys-rep to a laptop and open it in Nsight Systems"
}

stage_analyze() {  # figures + tables for the report (idle and contended C2C projections)
  python -m analysis.analyze --c2c-gbps 415.7 --out figures/figs
  python -m analysis.analyze --c2c-gbps 139.0 --out figures/figs_contended
  echo "Fig. 1 for the report: figures/figs/fig3_breakeven.png   numbers: figures/figs/tables.md"
}

# ---------------------------------------------------------------- driver ----

push() {
  [[ "$PUSH" == 1 ]] || return 0
  git add results figures logs 2>/dev/null || true
  git commit -qm "results: $1 ($(date +%m/%d\ %H:%M))" || true
  git pull -q --rebase && git push -q || echo "git push failed; push by hand later"
}

for s in $STAGES; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage '$s'. Stages: $DEFAULT_STAGES nsys"; exit 1; }
done

for s in $STAGES; do
  if [[ -f results/.done/$s && $s != analyze && $s != env ]]; then
    echo "--- skip $s (already done; rm results/.done/$s to redo)"
    continue
  fi
  echo; echo "=== $s  $(date '+%a %H:%M') ==="
  t0=$SECONDS
  "stage_$s"
  touch "results/.done/$s"
  echo "=== $s finished in $(( (SECONDS - t0) / 60 )) min"
  push "$s"
done

echo; echo "All requested stages done. Log: $LOG"
echo "Remember to STOP the instance in the AWS console when you are finished."
