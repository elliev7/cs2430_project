# cs2430_project

KV cache offloading for speculative decoding (Harvard CS 2430). Team: Mary Guan, Wency Suo,
Ellie Vitanov.

**Question.** When a verifier's shared-prefix KV cache lives in host memory instead of GPU
memory, what does reading or moving it cost a DFlash draft-then-verify round, and how should
speculative decoding change what, when and how KV is transferred? Setup: Qwen3-8B target with
the DFlash block-16 drafter, measured on L40S and A40 (PCIe) and GH200 (NVLink-C2C).
The agenda and its scope rules are in [CLAUDE.md](CLAUDE.md).

## Where things are

| Folder | What it holds |
|---|---|
| `kvoffload/` | The library. `cache.py` has the KV cache arms listed below; `hostmem.py` maps pinned host memory into the GPU; `gqa_attn.py`, `kv_host_attn.py` and `step_opt.py` are the attention and step-time variants; `tiny.py` builds tiny random models for CPU tests. |
| `experiments/` | Drivers that run on a GPU and write result rows: `run_arms.py` (the main sweep), `profile_step.py`, `measure_layers.py`, `linkbench.py`, `sm_read_bench.py`, `bench_kv_host_attn.py`. |
| `scripts/` | Shell pipelines that chain the drivers: `setup.sh`, `run_all.sh` (midterm sweep), `followups.sh` (GH200 follow-ups), `runpod_measure.sh`, `job.sh`. |
| `analysis/` | Cost models and figure builders, no GPU needed: `analyze.py`, `simulate.py` (copy versus zero-copy), `cpu_model.py`, and the report figure scripts. |
| `simulator/` | CPU replay of DFlash rounds with KV placement and host-to-GPU copies, calibrated against the GH200 results. See [docs/dflash_simulator.md](docs/dflash_simulator.md). |
| `tests/` | CPU tests for all of the above. |
| `results/` | Archived measurements by machine: `l40s/`, `gh200/`, `a40/`. Fresh runs write to the top of `results/`. |
| `figures/` | Generated figures by machine: `l40s/`, `gh200/`. |
| `docs/` | Midterm report, slides, GPU runbook, result write-ups, literature review, task specs and reviews. |
| `archive/` | Finished off-agenda work, kept for reference. See [archive/README.md](archive/README.md). |

## The KV cache arms

An arm is one way of holding the verifier's KV cache. Pass them to the drivers with `--arms`.

| Arm | Where the KV lives and how it reaches the GPU | Name before 2026-12-12 |
|---|---|---|
| `all_gpu` | All in GPU memory. The baseline. | `hbm` |
| `hf_roundtrip_copy` | In host memory, using Transformers' built-in offloading: every layer is copied to the GPU and back on every forward. | `hf_offload` |
| `copy_on_demand` | Accepted prefix in host memory; each layer is copied to the GPU when it is needed, so the step waits for the copy. | `ondemand` |
| `copy_prefetch` | Accepted prefix in host memory; layers are copied to the GPU ahead of use, starting while the drafter runs. | `ours` |
| `zerocopy` | Accepted prefix in host memory mapped into the GPU's address space; attention reads it in place, with no copy. | unchanged |

Archived result files and older docs use the old names. The loaders in `analysis/` and
`simulator/` and the `--arms` flag accept both; the mapping is in `kvoffload/arms.py`.
The result column `matches_hbm` (output identical to the all-GPU arm) keeps its old name.

## Quick start (laptop, CPU only)

Use Python 3.12 or newer, from the repo root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
git clone https://github.com/z-lab/dflash.git .deps/dflash && git -C .deps/dflash checkout 07ebd93
pip install -e .deps/dflash torch==2.13.0 transformers==5.15.0 pandas matplotlib tabulate pytest
python -m pytest                      # all CPU tests
python -m tests.test_kvoffload        # correctness: every arm matches the all-GPU cache
```

Everything is run as a module from the repo root, for example
`python -m experiments.run_arms --help` or `python -m analysis.simulate --help`.

## Running on a GPU machine

`bash scripts/setup.sh`, then `bash scripts/run_all.sh` or `bash scripts/followups.sh`.
The full procedure is in [docs/runbook.md](docs/runbook.md).

## Results and write-ups

- [docs/gh200_followups.md](docs/gh200_followups.md): GH200 rerun, zero-copy, eviction and profile follow-ups.
- [docs/a40_validation.md](docs/a40_validation.md): A40 validation of the step-time fixes.
- [docs/cpu_fit_gh200.md](docs/cpu_fit_gh200.md) and [docs/zero_copy_summary.md](docs/zero_copy_summary.md): cost-model notes.
- [docs/midterm_report/](docs/midterm_report/) and [docs/slides/](docs/slides/): the report and the deck.
- [docs/literature_review_kv_cache_2026-11-28.md](docs/literature_review_kv_cache_2026-11-28.md): related work, including the speculative-decoding gap.

## Layout change on 2026-12-12

The repo was flat until tag `pre-cleanup-2026-12-12`; older docs and logs use the old names.

| Old | New |
|---|---|
| `kvoffload.py` | `kvoffload/cache.py` (`from kvoffload import cache as ko`) |
| `python run_arms.py` and the other drivers | `python -m experiments.run_arms` |
| `python analyze.py`, `simulate.py`, `cpu_model.py` | `python -m analysis.<name>` |
| `python test_kvoffload.py` | `python -m tests.test_kvoffload` |
| `bash run_all.sh` | `bash scripts/run_all.sh` |
| `results/*.jsonl` (L40S) | `results/l40s/` |
| `kvplace/results/gh200/results/` | `results/gh200/` |
| `kvplace/kvdiag/dflash_*.py` | `simulator/dflash_*.py` |
| `figs_8k/`, `figs_zc/` and the rest | `figures/l40s/` |

Removed, and recoverable from the tag: the `kvdiag` stage harness (`audit`, `arms`,
`bench_attn`, `bench_link`, `profile`, `plot`, `summarize`) and its AWS launcher, which never
produced an archived result; exact duplicate result files; and run-state marker files.
