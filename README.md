# cs2430_project

KV cache offloading for speculative decoding (Harvard CS 2430). Team: Mary Guan, Wency Suo,
Ellie Vitanov.

**Question.** When a verifier's shared-prefix KV cache lives in host memory instead of GPU
memory, what does reading or moving it cost a DFlash draft-then-verify round, and how should
speculative decoding change what, when and how KV is transferred? Setup: Qwen3-8B target with
the DFlash block-16 drafter, measured on L40S and A40 (PCIe) and GH200 (NVLink-C2C).
The agenda and its scope rules are in [CLAUDE.md](CLAUDE.md).

## What was run where

| Machine | What ran | When | Rows |
|---|---|---|---|
| L40S (AWS g6e.2xlarge, PCIe) | Offload-budget sweep: prefix split, R = 36 to 0, ordinary and speculative, 8K and 16K, six prompts | 2026-11-05 | `results/l40s/midterm_*.jsonl` |
| L40S | Placement comparison: prefix split, interleaved and both rotations at 16K, two and three buffers | 2026-12 | `results/l40s/placement_16k/` |
| GH200 (Lambda, NVLink-C2C) | The same budget sweep; zero-copy against staged copying at 8K, 16K and 32K; step profile; link and in-kernel read bandwidth | 2026-11 | `results/gh200/` |
| A40 (RunPod, PCIe) | Correctness of every arm on CUDA; the once-per-byte attention path, preallocation and the host-reading kernel, timed with KV in GPU memory | 2026-11-15 | `results/a40/` |
| A40 (RunPod) | Drafter comparison in SGLang with the whole cache on the GPU: no drafter, EAGLE-3 chain and trees, DFlash, 24 prompts per context | 2026-12-14 and 15 | `results/a40_flashinfer/` |

The GH200 runs predate the placement modes, the once-per-byte attention path, preallocation
and the graph-captured forward, so none of those has been timed on a GH200.

## Where things are

| Folder | What it holds |
|---|---|
| `kvoffload/` | The library. `cache.py` has the KV cache arms listed below; `hostmem.py` maps pinned host memory into the GPU; `gqa_attn.py`, `kv_host_attn.py` and `step_opt.py` are the attention and step-time variants; `tiny.py` builds tiny random models for CPU tests. |
| `experiments/` | Drivers that run on a GPU and write result rows: `run_arms.py` (the main sweep), `profile_step.py`, `measure_layers.py`, `linkbench.py`, `sm_read_bench.py`, `bench_kv_host_attn.py`, and `run_drafters.py` (drafters in SGLang, no offloading). |
| `scripts/` | Shell pipelines that chain the drivers: `setup.sh`, `run_all.sh` (budget sweep), `followups.sh` (GH200 and A40 follow-ups), `run_drafters.sh` (drafter comparison), `runpod_measure.sh`, `job.sh`. |
| `analysis/` | Cost models and figure builders, no GPU needed: `analyze.py` (the pipeline model and the budget tables), `fig_budget_both.py`, `fig_placement.py`, `report_figs.py`, `fig_drafters.py`, `simulate.py` (copy versus zero-copy), `cpu_model.py`. |
| `simulator/` | CPU replay of DFlash rounds with KV placement and host-to-GPU copies, calibrated against the GH200 results. See [docs/dflash_simulator.md](docs/dflash_simulator.md). |
| `tests/` | CPU tests for all of the above. |
| `results/` | Archived measurements by machine: `l40s/`, `gh200/`, `a40/`, `a40_flashinfer/`. Fresh runs write to the top of `results/`. |
| `figures/` | Generated figures by machine: `l40s/`, `gh200/`, `a40/`, `a40_flashinfer/`. |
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

The offloaded arms also take a placement: `--resident-layers R` sets how many layers' KV the
GPU holds, and `--resident-mode` picks which ones. `first` (the default) keeps layers 0 to R-1,
`last` keeps the last R, and `interleaved` spreads the R layers evenly. Two more modes are for
`copy_prefetch` only. `rotate_fullcopy` is rotation as in Pie: every layer has a CPU copy, and
the GPU holds R layers plus `--num-slots` spare buffers. A layer held in CPU memory is fetched
into a spare buffer before its turn, and when it runs, the layer that ran just before it gives
up its buffer. `rotate_writeback` also writes that layer back to the CPU in full. Pass a comma
list to compare placements in one run; details are in the docstring of `kvoffload/cache.py`.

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

## Rebuilding the report's numbers from the archived rows (no GPU)

Each command reads rows under `results/` and takes a few seconds. `--out` keeps the tracked
figures untouched.

| Command | What it rebuilds |
|---|---|
| `python -m analysis.fig_budget_both --out /tmp/budget` | The offload-budget figure (both machines, 8K and 16K) and the measured budgets it prints: 0.03 and 0.58 on the L40S at 8K, 0.99 for speculative decoding on the GH200. |
| `python -m analysis.analyze --runs results/l40s/midterm_8k.jsonl --linkbench "results/l40s/linkbench_*.csv" --out /tmp/l40s_8k` | `tables.md` with the model inputs (step times, tokens per step), budgets, and model against measurement for one machine and context. |
| `python -m analysis.fig_placement --out /tmp/placement` | The placement comparison at 16K on the L40S (prefix split, interleaved, both rotations) from `results/l40s/placement_16k/`, with the overhead table it prints: 1.58, 1.19, 1.43 and 1.18 for speculative decoding at half the cache offloaded. |
| `python -m analysis.report_figs` | The GH200 transfer-method figures: host-read bandwidth by access pattern, the step profile, zero-copy against staged copying by context. Writes to `figures/gh200/figs_report/`. |
| `python -m analysis.fig_drafters --results results/a40_flashinfer --out /tmp/drafters` | The drafter table and figure. Add `--divergence results/a40_flashinfer/none_logprobs_*.jsonl` for where outputs first differ. |
| `python -m tests.test_kvoffload` | Every arm and placement against the all-GPU cache on a tiny random model, including rollback of rejected tokens and the rotation traffic counts. |

`fig_placement` also takes `--runs` with any `run_arms` output and `--watch SECONDS`, which
redraws the figure while a run is still writing rows.

## Running on a GPU machine

`bash scripts/setup.sh`, then `bash scripts/run_all.sh` or `bash scripts/followups.sh`.
The full procedure is in [docs/runbook.md](docs/runbook.md).

The drafter comparison needs a second environment with SGLang 1.0.0:
`PY_SGLANG=/path/to/sglang-venv/bin/python bash scripts/run_drafters.sh`. Its header lists the
stages and the settings that produced `results/a40_flashinfer/`.

## Results and write-ups

- [docs/gh200_followups.md](docs/gh200_followups.md): GH200 rerun, zero-copy, eviction and profile follow-ups.
- [docs/a40_validation.md](docs/a40_validation.md): A40 validation of the step-time fixes.
- [docs/cpu_fit_gh200.md](docs/cpu_fit_gh200.md) and [docs/zero_copy_summary.md](docs/zero_copy_summary.md): cost-model notes.
- [docs/midterm_report/](docs/midterm_report/) and [docs/slides/](docs/slides/): the report and the deck.
- [docs/literature_review_kv_cache_2026-11-28.md](docs/literature_review_kv_cache_2026-11-28.md): related work, including the speculative-decoding gap.

## Known limitations and untested paths

Restrictions the code does not check, and paths that have not been run. Restrictions that are
checked (batch size 1, full-attention targets, `max_len` overflow, arms that CUDA graphs reject)
raise an error and are not listed here.

- **GPU runs since the 2026-12-12 restructure and arm rename:** the SGLang drafter comparison
  on an A40 (`experiments/run_drafters.py`, rows in `results/a40_flashinfer/`) and the L40S
  placement comparison (`experiments/run_arms.py`, rows in `results/l40s/placement_16k/`).
  `scripts/run_all.sh`,
  `scripts/followups.sh`, `experiments/profile_step.py` and the Triton kernel have not been run
  from the new layout; their archived rows come from the flat layout and use the old arm names.
- **Placement modes (`interleaved`, `rotate_fullcopy`, `rotate_writeback`):** run on an L40S
  only.
- **`--attn dflash_gqa_fold`, `--prealloc`, `--compile` and `--cuda-graph`:** timed on an A40 with
  the KV in GPU memory. With offloaded layers, only `--attn dflash_gqa_fold` was timed, on one
  16K prompt (`results/a40/profile_gqa_16k.jsonl`); `--cuda-graph` with `zerocopy` has not been
  timed. None has run on a GH200.
- **Drafter comparison in SGLang (`scripts/run_drafters.sh`):** run on A40s only, SGLang 1.0.0, in
  an environment separate from `.venv` that `scripts/setup.sh` does not create. It needs `ninja`
  on `PATH`, and DFlash needs a CUDA 13 toolkit (`CUDA_HOME` and `PATH` pointing at it): with the
  CUDA 12.8 toolkit its sampling kernel does not compile.
- **Two drafter result sets that must not be mixed:** `results/a40_flashinfer/` (SGLang's default
  attention backend; every drafter on the same 24 prompts per context, one instance) and
  `results/a40/` (`triton`, 6 prompts, a different A40 instance). Greedy no-drafter
  output differs between the two backends on 8 of 12 prompts, and `triton` has a slower
  multi-token verification step (EAGLE-3 16-token tree 59 against 39 ms at 8K; DFlash 46 against
  40 ms), so the `triton` rows understate every drafter that verifies more than a short chain.
- **The 16K prompt set is not uniformly 16K:** `speed:throughput_16k` prompts are used untruncated
  and one of the 24 is 33K tokens. Comparisons between drafters are paired per prompt, so this
  affects the mean for a context, not the differences.
- **The EAGLE-3 settings sweep** (`drafters_tune_*.jsonl`) ran with kernels compiled by the CUDA
  12.8 toolkit and default sampling; the 24-prompt rows used CUDA 13.0 and
  `sampling_backend=pytorch`. EAGLE-3 outputs and step times were identical under both toolkits.
- **`kvoffload/kv_host_attn.py` (Triton kernel):** run on an A40 in bf16 and fp16. Not run on
  the GH200, with batch size above 1, or under the Triton interpreter.
- **`kv_host_attn` default `nsplit`:** tuned for K/V in mapped host memory (about 4 programs
  per SM). With K/V in GPU memory an A40 kernel-only sweep was faster at `nsplit=8`
  (0.071 / 0.129 / 0.243 ms against 0.086 / 0.156 / 0.291 ms at 32 to 48).
- **`kvoffload/gqa_attn.py`:** builds its own causal mask and assumes unpadded inputs. The
  DFlash loop only uses batch size 1, and nothing checks for padding.
- **`kvoffload/step_opt.py`:** written against the Qwen3 decoder layer in transformers 5.15;
  another version may not have the same layer structure.
- **`analysis/simulate.py`:** `eta` (the share of link bandwidth that in-place reads achieve)
  is an input, not a measurement.
- **`analysis/cpu_model.py` and `simulator/`:** the limits of each fit are stated in
  [docs/cpu_fit_gh200.md](docs/cpu_fit_gh200.md) and
  [docs/dflash_simulator.md](docs/dflash_simulator.md).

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
