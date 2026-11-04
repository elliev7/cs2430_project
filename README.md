# cs2430_project
KV Cache Offloading for Speculative Decoding

## Project status (for the team)

_Last updated: Nov 3_

### Done
- **Kit is in this repo.** The full runbook is below.
  - `kvoffload.py`: KV offload manager with four arms (`hbm`, `hf_offload`, `ondemand`, `ours`)
  - `test_kvoffload.py`: correctness test
  - `linkbench.py`: CPU↔GPU link benchmark
  - `run_arms.py`: experiment driver
  - `analyze.py`: figures and the go/no-go table
- **Correctness test passes on a Mac (CPU).** Every offloaded arm produces outputs identical to the all-GPU cache.
- **SPEED-Bench checked.** Usable (unmasked) prompts: 905 (2k), 808 (8k), 787 (16k), far more than we need.
  - Masked rows are skipped automatically.
  - `run_arms.py` shuffles with a fixed seed, so the prompts are a representative, reproducible sample.
- **C2C numbers chosen** for the Grace Hopper projection (see below).

### Waiting on
- **AWS GPU quota.** "Running On-Demand G and VT instances" in `<us-west-1>`: requested 16 vCPUs (currently 0), enough for two g6e.2xlarge instances (1× NVIDIA L40S 48 GB, PCIe-attached). Check status under Service Quotas → Quota request history.
- **Fallback if it stalls:** any single 40–80 GB PCIe GPU (e.g., a university cluster) runs the same steps.

### Numbers for the C2C projection
| Value | What it is | Source |
|---|---|---|
| **415.7 GB/s** | Pinned host → GPU `cudaMemcpy` (the transfer our offload does) | Fig. 5 |
| **139.0 GB/s** | GPU reading CPU memory while the CPU also loads the link (pessimistic case) | Fig. 7 |
| **169.6 GB/s** | GPU → pinned host, the slower writeback direction (motivates writeback suppression) | Fig. 5 |

Source: Fusco et al. 2024, *Understanding Data Movement in Tightly Coupled Heterogeneous Systems: A Case Study with the Grace Hopper Superchip*, arXiv:2408.11556. Measured on GH200 (Alps), NVIDIA driver 535.129.03, CUDA 12.3. Projections to Blackwell/GB200 are estimates.

### Next steps once the quota is approved
1. Launch a g6e.2xlarge with the "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)" and a 150 GB disk. SSH in, work inside `tmux`, and install per Setup below.
2. Run `python test_kvoffload.py` on the GPU. It must pass before anything else.
3. Run `python linkbench.py`: link characterization (midterm deliverable 1).
4. Reproduce the DFlash baseline with `--reasoning off` (deliverable 2).
5. Do a 2-prompt pilot, then the four-arm sweep at 2k/8k/16k context, block sizes 1 and 16 (deliverable 3).
6. Run the break-even sweep (`--resident-layers`), the prefetch ablations, and one Nsight trace.
7. Run `analyze.py` with `--c2c-gbps 415.7` and again with `139.0`, then make the go/no-go call (deliverable 4) and write the report.

Commit `results/` after every run so everyone can analyze locally.

### Setting up your laptop
Follow Setup step 4 below, using Python 3.12 (macOS's built-in 3.9 is too old). `python test_kvoffload.py` should end with `outputs identical across arms: True`.
