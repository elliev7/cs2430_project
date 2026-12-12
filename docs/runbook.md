# Runbook: running the experiments on a GPU machine

Written for the midterm L40S runs (Mary, Nov 4); commands updated for the current layout.
Run everything from the repo root.

## Numbers for the C2C projection
| Value | What it is | Source |
|---|---|---|
| **415.7 GB/s** | Pinned host → GPU `cudaMemcpy` (the transfer our offload does) | Fig. 5 |
| **139.0 GB/s** | GPU reading CPU memory while the CPU also loads the link (pessimistic case) | Fig. 7 |
| **169.6 GB/s** | GPU → pinned host, the slower writeback direction (motivates writeback suppression) | Fig. 5 |

Source: Fusco et al. 2024, *Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace Hopper Superchip*, arXiv:2408.11556. Measured on GH200 (Alps), NVIDIA driver 535.129.03, CUDA 12.3. Projections to Blackwell/GB200 are estimates.

---

## Runbook (GPU machine)

### 1. Launch the instance
- EC2 → Launch instance, region **us-west-1**
- Instance type **g6e.2xlarge** (1× L40S 48 GB on PCIe, 8 vCPU, 64 GiB RAM)
- AMI: **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)**
- Storage: **150 GB** gp3 (models + HF cache are ~25 GB; the rest is headroom)
- SSH in as `ubuntu`

### 2. Set up (once, ~10 min)
```bash
git clone https://github.com/elliev7/cs2430_project.git
cd cs2430_project
bash scripts/setup.sh
```
`scripts/setup.sh` makes `.venv/`, clones DFlash at the pinned commit `07ebd93` into `.deps/dflash`, installs the pinned stack (torch 2.13, transformers 5.15), checks that torch can see the GPU, and downloads Qwen3-8B, the DFlash drafter, and the SPEED-Bench splits.

If it says torch cannot see the GPU, the driver is older than the torch wheel's CUDA build. Follow the printed hint (reinstall torch 2.13.0 from the matching CUDA index).

### 3. Run everything
```bash
tmux new -s run          # keeps running if SSH drops; reattach with: tmux attach -t run
bash scripts/run_all.sh          # or PUSH=1 bash scripts/run_all.sh to auto-commit/push results after each stage
```
Detach with `Ctrl-b d` and close the laptop. Output is also saved to `logs/run_all_<time>.log`.

**After ~15 minutes**, look at the end of the `pilot` stage. It prints whether all arms match HBM-only token for token, plus an upper-bound time estimate for the rest. If the estimate is too long, stop (`Ctrl-c`) and rerun with fewer prompts, e.g. `N_ARMS=4 N_SWEEP=4 bash scripts/run_all.sh`. Finished stages are skipped.

### 4. Stages, in order

| Stage | What it runs | Report section it fills |
|---|---|---|
| `env` | `nvidia-smi`, PCIe link, CPU, package versions → `results/env_<host>.txt` | Setup (driver/CUDA TODO) |
| `test` | `tests/test_kvoffload.py` on the GPU (**stops the script if it fails**) | Correctness |
| `linkbench` | H2D/D2H bandwidth, alone and under a GEMM; 1 copy vs 8 per-head copies | Link characterization |
| `pilot` | 2 prompts at 16k, all arms, AR + spec → `results/pilot/` | Sanity check + time estimate |
| `repro` | HBM-only, AR (block 1) vs DFlash (block 16) on gsm8k, 16 prompts | Baseline reproduction |
| `arms` | All four arms at full offload (R=0), AR + spec, 2k/8k/16k, 8 prompts each | Fig. 2, arms comparison |
| `sweep` | HBM + ours at R = 0, 9, 18, 27 resident layers, AR + spec, 2k/8k/16k, 6 prompts each | **Fig. 1 (`fig3_breakeven.png`)** + Table 2 |
| `ablate` | Ours at 16k, slots 1/2/3 × phase prefetch on/off, spec only, 4 prompts | Design ablation (optional for midterm) |
| `analyze` | `analysis/analyze.py` at 415.7 GB/s → `figures/figs/`, and at 139.0 GB/s → `figures/figs_contended/` | All figures and tables |
| `nsys` | *(not in the default run)* one Nsight Systems trace | Overlap evidence (weeks 7–8) |

Run only some stages: `bash scripts/run_all.sh sweep analyze`. Redo a stage: `rm results/.done/<stage>` and rerun it.
Change sizes with environment variables: `CTXS="8k 16k"`, `N_ARMS`, `N_SWEEP`, `N_ABL`, `NEW_TOK`, `RESIDENT="0,9,18,27"`.

Splitting across **two instances** (the quota allows two): on machine A run `bash scripts/run_all.sh env test linkbench pilot repro arms`, on machine B run `bash scripts/run_all.sh env test sweep ablate`. Push both, then run `bash scripts/run_all.sh analyze` on either machine after `git pull`. Both machines must be the same instance type.

### 5. Get the results out and shut down
```bash
git add results figures logs && git commit -m "L40S results" && git push
```
(If git asks for a password, use a GitHub personal access token, or `scp -r` the folders to your laptop.)
Then **stop the instance** in the EC2 console. A stopped instance only bills for its disk.

### Outputs
- `figures/figs/fig3_breakeven.png`: **Figure 1 of the midterm report**
- `figures/figs/tables.md`: token-match rate, baseline table (AR vs DFlash tok/s, τ), go/no-go table (HBM step time T, f\* on PCIe and C2C)
- `figures/figs/fig1_link_bw.png`, `figures/figs/fig2_arms.png`: link curve and four-arm bars
- `figures/figs_contended/`: the same figures, projected with contended C2C (139.0 GB/s)
- `results/*.jsonl`: one line per run; `results/linkbench_*.csv`; `results/env_<host>.txt`

---

## Running pieces by hand
`scripts/run_all.sh` only wraps these commands, so you can run any of them directly:
```bash
source .venv/bin/activate
python -m tests.test_kvoffload
python -m experiments.linkbench
python -m experiments.run_arms --dataset gsm8k --max-samples 16 --arms all_gpu --block-sizes 1,16 --out results/repro_gsm8k.jsonl
python -m experiments.run_arms --dataset speed:throughput_16k --max-samples 6 --arms all_gpu,copy_prefetch \
    --resident-layers 0,9,18,27 --block-sizes 1,16 --out results/sweep_16k.jsonl
python -m analysis.analyze --c2c-gbps 415.7 --out figures/figs
```
`experiments/run_arms.py` **appends** to `--out`, so delete the file first if you rerun the same configuration. Otherwise you get duplicate rows.

## Setting up your laptop (CPU, for tests and analysis only)
Use Python 3.12 (macOS's built-in 3.9 is too old):
```bash
python3.12 -m venv .venv && source .venv/bin/activate
git clone https://github.com/z-lab/dflash.git .deps/dflash && git -C .deps/dflash checkout 07ebd93
pip install -e .deps/dflash torch==2.13.0 transformers==5.15.0 pandas matplotlib tabulate
python -m tests.test_kvoffload      # should end with: outputs identical across arms: True
python -m analysis.analyze --c2c-gbps 415.7 --out figures/figs   # after pulling results/ from the GPU run
```
