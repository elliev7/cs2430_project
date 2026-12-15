#!/usr/bin/env bash
# run_drafters.sh -- drafter comparison in SGLang, whole KV cache on the GPU (experiments/run_drafters.py).
#   PY_SGLANG=/path/to/sglang-venv/bin/python bash scripts/run_drafters.sh                # all stages
#   PY_SGLANG=... bash scripts/run_drafters.sh tune                                       # only these
#   PY_SGLANG=... EAGLE3_TUNED=5:8:32 bash scripts/run_drafters.sh report figures
# Stages
#   prompts  token ids per context for a tuning set (TUNE_N prompts after the first TUNE_SKIP) and a reporting
#            set (the first N prompts that are not in the tuning set)
#   tune     EAGLE-3 settings sweep (GRID, steps:topk:tokens) on the tuning set only; a point that already has
#            rows is skipped, so a second run with a different GRID adds to the sweep
#   report   every drafter in DRAFTERS on the reporting set; a drafter that already has rows is skipped
#   logprobs no-drafter run on the reporting set that records the top two log-probabilities per position
#   figures  sweep table, the figure and tables, and where each drafter's output first leaves the no-drafter one
# results/a40_flashinfer was produced with
#   N=24 TUNE_SKIP=6 ENGINE_ARGS=sampling_backend=pytorch CUDA_HOME=/usr/local/cuda-13.0 PATH=$CUDA_HOME/bin:$PATH
# Choose EAGLE3_TUNED from the sweep table before running report; the reporting set is never used to choose it.
# Knobs: RESULTS (results/a40_flashinfer), CONTEXTS ("8k 16k"), N (24), TUNE_SKIP (6), TUNE_N (4),
#        NEW_TOKENS (256), DRAFTERS, GRID,
#        ENGINE_ARGS (extra sgl.Engine arguments, KEY=VALUE, applied to every run and written to every row; empty means SGLang's defaults).
set -euo pipefail
cd "$(dirname "$0")/.."

RESULTS=${RESULTS:-results/a40_flashinfer}
CONTEXTS=${CONTEXTS:-"8k 16k"}
N=${N:-24}
TUNE_SKIP=${TUNE_SKIP:-6}
TUNE_N=${TUNE_N:-4}
NEW_TOKENS=${NEW_TOKENS:-256}
DRAFTERS=${DRAFTERS:-"none dflash eagle3_chain4 eagle3_tree16 eagle3_tree32"}
GRID=${GRID:-"3:1:4 3:4:8 3:4:16 5:4:16 5:8:32 6:10:32 6:10:64"}
ENGINE_ARGS=${ENGINE_ARGS-""}
EAGLE3_TUNED=${EAGLE3_TUNED:-}
PY_REPO=${PY_REPO:-.venv/bin/python}
STAGES=${*:-"prompts tune report logprobs figures"}

mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/drafters_$(date -u +%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

engine_flags() { for kv in $ENGINE_ARGS "$@"; do printf -- '--engine-arg %s ' "$kv"; done; }
eagle3_flags() { IFS=: read -r steps topk tokens <<< "$1"
                 echo "speculative_num_steps=$steps speculative_eagle_topk=$topk speculative_num_draft_tokens=$tokens"; }
has_rows()     { [[ -f "$1" ]] && grep -q -E "\"drafter\": \"($2)\"" "$1"; }
has_point()    { IFS=: read -r steps topk tokens <<< "$2"
                 [[ -f "$1" ]] && grep -q -F "\"speculative_num_steps\": $steps, \"speculative_eagle_topk\": $topk, \"speculative_num_draft_tokens\": $tokens}" "$1"; }
need_sglang()  { [[ -n "${PY_SGLANG:-}" ]] || { echo "ERROR: set PY_SGLANG to the SGLang environment's python"; exit 1; }
                 nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
                 "$PY_SGLANG" -m pip freeze | grep -i -E "^(sglang|torch|transformers|flashinfer|triton)" || true
                 echo "ENGINE_ARGS=$ENGINE_ARGS"; }

stage_prompts() {
  for c in $CONTEXTS; do
    [[ -f "$RESULTS/drafter_prompts_tune_$c.json" ]] || "$PY_REPO" -m experiments.run_drafters prompts \
        --dataset "speed:throughput_$c" --skip "$TUNE_SKIP" --max-samples "$TUNE_N" --out "$RESULTS/drafter_prompts_tune_$c.json"
    [[ -f "$RESULTS/drafter_prompts_$c.json" ]] || "$PY_REPO" -m experiments.run_drafters prompts \
        --dataset "speed:throughput_$c" --max-samples "$N" --exclude-prompts "$RESULTS/drafter_prompts_tune_$c.json" \
        --out "$RESULTS/drafter_prompts_$c.json"
  done; }

stage_tune() {
  need_sglang
  for c in $CONTEXTS; do
    for point in $GRID; do
      if has_point "$RESULTS/drafters_tune_$c.jsonl" "$point"; then echo "== tune $c EAGLE-3 $point: rows exist, skipped"; continue; fi
      echo "== tune $c EAGLE-3 $point"
      # shellcheck disable=SC2046
      "$PY_SGLANG" -m experiments.run_drafters run --prompts "$RESULTS/drafter_prompts_tune_$c.json" \
          --drafter eagle3_tuned --max-new-tokens "$NEW_TOKENS" $(engine_flags $(eagle3_flags "$point")) \
          --out "$RESULTS/drafters_tune_$c.jsonl"
    done
  done; }

stage_report() {
  need_sglang
  for c in $CONTEXTS; do
    out="$RESULTS/drafters_$c.jsonl"
    for d in $DRAFTERS ${EAGLE3_TUNED:+eagle3_tuned}; do
      names=$d; [[ $d == eagle3_chain4 ]] && names="eagle3_chain4|eagle3"
      if has_rows "$out" "$names"; then echo "== report $c $d: rows exist, skipped"; continue; fi
      extra=""; [[ $d == eagle3_tuned ]] && extra=$(eagle3_flags "$EAGLE3_TUNED")
      echo "== report $c $d"
      # shellcheck disable=SC2046,SC2086
      "$PY_SGLANG" -m experiments.run_drafters run --prompts "$RESULTS/drafter_prompts_$c.json" \
          --drafter "$d" --max-new-tokens "$NEW_TOKENS" $(engine_flags $extra) --out "$out"
    done
  done; }

stage_logprobs() {
  need_sglang
  for c in $CONTEXTS; do
    out="$RESULTS/none_logprobs_$c.jsonl"
    if [[ -f "$out" ]]; then echo "== logprobs $c: file exists, skipped"; continue; fi
    echo "== logprobs $c"
    # shellcheck disable=SC2046
    "$PY_SGLANG" -m experiments.run_drafters run --prompts "$RESULTS/drafter_prompts_$c.json" \
        --drafter none --max-new-tokens "$NEW_TOKENS" --top-logprobs 2 $(engine_flags) --out "$out"
  done; }

stage_figures() {
  tune_files=$(ls "$RESULTS"/drafters_tune_*.jsonl 2>/dev/null || true)
  logprob_files=$(ls "$RESULTS"/none_logprobs_*.jsonl 2>/dev/null || true)
  # shellcheck disable=SC2086
  [[ -z "$tune_files" ]] || "$PY_REPO" -m analysis.fig_drafters --tune $tune_files
  "$PY_REPO" -m analysis.fig_drafters --results "$RESULTS"
  # shellcheck disable=SC2086
  [[ -z "$logprob_files" ]] || "$PY_REPO" -m analysis.fig_drafters --results "$RESULTS" --divergence $logprob_files; }

for s in $STAGES; do
  start=$SECONDS
  "stage_$s"
  echo "== stage $s done in $((SECONDS - start)) s"
done
echo ALL_DONE
