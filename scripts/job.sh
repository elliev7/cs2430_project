#!/usr/bin/env bash
# job.sh -- unattended GH200 run: setup once, then every default run_all stage.
cd "$(dirname "$0")/.."
mkdir -p logs results/.done
export CTXS="8k 16k"                 # match Ellie's midterm_8k / midterm_16k L40S files
export RESIDENT="0,9,18,27,32,36"    # same resident-layer sweep as her midterm files
echo "START $(date -u +%FT%TZ) host=$(hostname)" >> logs/job_status.txt
if [[ ! -f results/.done/setup ]]; then
  echo "SETUP_BEGIN $(date -u +%FT%TZ)" >> logs/job_status.txt
  if bash scripts/setup.sh > logs/setup.log 2>&1; then
    touch results/.done/setup
    echo "SETUP_OK $(date -u +%FT%TZ)" >> logs/job_status.txt
  else
    echo "EXIT=setup_failed $(date -u +%FT%TZ)" >> logs/job_status.txt
    exit 1
  fi
fi
bash scripts/run_all.sh; rc=$?
echo "EXIT=$rc $(date -u +%FT%TZ)" >> logs/job_status.txt
exit $rc
