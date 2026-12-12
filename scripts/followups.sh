#!/usr/bin/env bash
# followups.sh -- GH200 follow-up experiments, serial, bounded, resumable (results/.done/f_<stage>).
#   bash scripts/followups.sh                 # all stages below in order
#   bash scripts/followups.sh zc16 evict      # only these
# Each stage prints its wall time. Knobs: N (prompts per config, default 4).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
N=${N:-4}
STAGES=${*:-"hostmem smread profile profile_gqa prealloc zc16 zc8 layers evict zc32 kernel summarize"}
mkdir -p results/.done logs
LOG=logs/followups_$(date +%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1
RUN="python -m experiments.run_arms --max-new-tokens 256"
echo "START $(date -u +%FT%TZ)" >> logs/followups_status.txt

stage_hostmem()  { python -c "from kvoffload import hostmem; hostmem.selftest()"; }
stage_smread()   { python -m experiments.sm_read_bench; }
stage_profile()  { rm -f results/profile_16k.jsonl
                   python -m experiments.profile_step --dataset speed:throughput_16k --arms all_gpu,copy_prefetch:36,copy_prefetch:0,zerocopy:0 \
                       --block-sizes 1,16 --steps 10 --out results/profile_16k.jsonl; }
stage_profile_gqa() { rm -f results/profile_gqa_16k.jsonl
                   # T1: non-prealloc attention variants at block 16 only (at block 1 both hand off to stock sdpa)
                   for a in sdpa dflash_gqa dflash_gqa_fold; do
                     python -m experiments.profile_step --dataset speed:throughput_16k --arms all_gpu,copy_prefetch:36,copy_prefetch:0,zerocopy:0 \
                         --block-sizes 16 --steps 10 --attn $a --out results/profile_gqa_16k.jsonl; done
                   # prealloc variants: all_gpu and copy_prefetch:36 only (prealloc does nothing on copy_prefetch:0 / zerocopy:0)
                   for a in sdpa dflash_gqa dflash_gqa_fold; do
                     python -m experiments.profile_step --dataset speed:throughput_16k --arms all_gpu,copy_prefetch:36 \
                         --block-sizes 1,16 --steps 10 --attn $a --prealloc --out results/profile_gqa_16k.jsonl; done; }
stage_prealloc() { rm -f results/prealloc_b1_16k.jsonl
                   # T1 1b: does preallocating resident KV remove the block-1 output mismatch vs hbm?
                   # READ: compare out_hash per prompt_idx of the --prealloc rows (arms all_gpu and copy_prefetch) against the stock
                   # hbm rows (no "prealloc" key). matches_hbm inside the --prealloc run compares prealloc vs prealloc,
                   # so ignore it; the cross-run hash comparison is what matters.
                   $RUN --dataset speed:throughput_16k --max-samples 2 --arms all_gpu,copy_prefetch --resident-layers 36 \
                        --block-sizes 1 --out results/prealloc_b1_16k.jsonl
                   $RUN --dataset speed:throughput_16k --max-samples 2 --arms all_gpu,copy_prefetch --resident-layers 36 \
                        --block-sizes 1 --prealloc --out results/prealloc_b1_16k.jsonl; }
stage_zc16()     { rm -f results/zc_16k.jsonl
                   $RUN --dataset speed:throughput_16k --max-samples "$N" --arms all_gpu,copy_prefetch,zerocopy --zc-split 0,1 \
                        --resident-layers 0,18 --block-sizes 1,16 --out results/zc_16k.jsonl
                   # split rows at tail 64 ran above (--zc-split 0,1); larger windows with hbm for matches_hbm
                   for tk in 2048 8192; do
                     $RUN --dataset speed:throughput_16k --max-samples "$N" --arms all_gpu,zerocopy --zc-split 1 \
                          --resident-layers 0 --tail-keep "$tk" --block-sizes 1,16 --out results/zc_16k.jsonl; done; }
stage_zc8()      { rm -f results/zc_8k.jsonl
                   $RUN --dataset speed:throughput_8k --max-samples "$N" --arms all_gpu,copy_prefetch,zerocopy --zc-split 0,1 \
                        --resident-layers 0,18 --block-sizes 1,16 --out results/zc_8k.jsonl
                   # split rows at tail 64 ran above (--zc-split 0,1); larger windows with hbm for matches_hbm
                   for tk in 2048 8192; do
                     $RUN --dataset speed:throughput_8k --max-samples "$N" --arms all_gpu,zerocopy --zc-split 1 \
                          --resident-layers 0 --tail-keep "$tk" --block-sizes 1,16 --out results/zc_8k.jsonl; done; }
stage_layers()   { for c in 8k 16k; do rm -f "results/layer_times_$c.jsonl"
                     python -m experiments.measure_layers --dataset "speed:throughput_$c" --max-samples "$N" \
                         --block-sizes 1,16 --out "results/layer_times_$c.jsonl"; done; }
stage_evict()    { rm -f results/evict_16k.jsonl
                   # policy = (which layers resident, how many recent tokens stay in HBM per layer)
                   for tk in 2048 8192; do
                     $RUN --dataset speed:throughput_16k --max-samples "$N" --arms all_gpu,copy_prefetch,zerocopy --zc-split 0,1 \
                          --resident-layers 0 --tail-keep "$tk" --block-sizes 1,16 --out results/evict_16k.jsonl; done
                   $RUN --dataset speed:throughput_16k --max-samples "$N" --arms all_gpu,copy_prefetch,zerocopy \
                        --resident-layers 18 --resident-mode last --block-sizes 1,16 --out results/evict_16k.jsonl; }
stage_zc32()     { rm -f results/zc_32k.jsonl
                   $RUN --dataset speed:throughput_32k --max-samples 3 --arms all_gpu,copy_prefetch,zerocopy --zc-split 0,1 \
                        --resident-layers 0 --block-sizes 1,16 --out results/zc_32k.jsonl
                   for tk in 2048 8192; do
                     $RUN --dataset speed:throughput_32k --max-samples 3 --arms all_gpu,zerocopy --zc-split 1 \
                          --resident-layers 0 --tail-keep "$tk" --block-sizes 1,16 --out results/zc_32k.jsonl; done; }
stage_kernel()    { TRITON_INTERPRET=1 python -m tests.test_kv_host_attn && python -m tests.test_kv_host_attn && python -m experiments.bench_kv_host_attn; }
stage_summarize(){ python -m analysis.summarize_followups; }

for s in $STAGES; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage $s"; exit 1; }
done
rc=0
for s in $STAGES; do
  if [[ -f results/.done/f_$s && $s != summarize ]]; then echo "--- skip $s (done)"; continue; fi
  echo; echo "=== $s  $(date '+%a %H:%M') ==="; t0=$SECONDS
  if "stage_$s"; then touch "results/.done/f_$s"; echo "=== $s ok in $(( (SECONDS - t0) / 60 )) min"
  else rc=1; echo "=== $s FAILED after $(( (SECONDS - t0) / 60 )) min (continuing with the next stage)"; echo "FAILED $s $(date -u +%FT%TZ)" >> logs/followups_status.txt; fi
done
echo "EXIT=$rc $(date -u +%FT%TZ)" >> logs/followups_status.txt
echo "All stages attempted, rc=$rc. Log: $LOG"
