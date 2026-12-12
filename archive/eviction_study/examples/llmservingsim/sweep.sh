#!/bin/zsh
cd "$(dirname "$0")/../.." || exit 1
B() { python3 examples/llmservingsim/policy_bench.py run "$@"; }
R=results/llmservingsim/policies
SEEDS=11,12,13,14,15
ALL=${POLS:-upstream,lfu,gdsf,cost_idle,cost_idle_hole,reuse_prob,slru,candidate,oracle}
mkdir -p $R
what=${1:-all}
if [[ $what == e1 || $what == all ]]; then
  B --policies $ALL --seeds $SEEDS --n 600 --cap 384,640,1024,1536 --jobs 5 --out $R/e1_capacity.jsonl
fi
if [[ $what == e2 || $what == all ]]; then
  for a in 0.6 1.2; do
    B --policies $ALL --seeds $SEEDS --n 600 --cap 640 --alpha $a --jobs 5 --out $R/e2_workload.jsonl
  done
  B --policies $ALL --seeds $SEEDS --n 600 --cap 640 --shift --jobs 5 --out $R/e2_workload.jsonl
fi
if [[ $what == e3 || $what == all ]]; then
  H=${HPOLS:-upstream,lfu,candidate,host_first,oracle}
  B --policies $H --seeds $SEEDS --n 600 --cap 640 --host pcie,nvlink --host-gb 2,512 --jobs 5 --out $R/e3_host.jsonl
fi
