# Task (identical for every agent)

Decide which simulation setup the kvplace project should use for its serving experiment, and say
exactly what each simulator is responsible for.

## Context

- Course project (CS243). Results freeze November 30, 2026; presentation December 1. Today is
  November 28.
- System under study: Qwen3-8B target with a DFlash block-16 drafter (speculative decoding: one
  drafter forward proposes up to 15 tokens, one width-16 verifier call checks them). KV cache for
  long shared document prefixes can live on GPU memory or on host memory. On a GH200 the host link
  is NVLink-C2C; on an L40S it is PCIe.
- The serving experiment's independent variable is KV placement: which requests' / documents'
  prefix KV stays on the GPU when memory is tight, and what a host-to-GPU fetch costs a verifier
  batch.
- Two candidate simulators exist:
  1. Upstream LLMServingSim (casys-kaist, vLLM-style scheduler + block pool, ASTRA-Sim backend),
     cloned at `~/code/LLMServingSim`, driven through runtime wrappers.
  2. The project's own CPU replay in `kvdiag/` (`dflash_sim.py`, `dflash_server.py`,
     `dflash_gh200.py`), calibrated against GH200 measurements.
- A handoff (`docs/dflash_handoff.md`) asked for a half-day evaluation of upstream. Its decision
  rule: use upstream if a trace shows shared allocation, capacity-related deferral, a charged
  DFlash round, and where a host-to-GPU prefix copy makes a verifier batch wait.

## Evidence you may read (repo root `/Users/wencysuo/code/kvplace`)

- `docs/llmservingsim_eval.md` — the evaluation write-up
- `docs/dflash_handoff.md`, `docs/dflash_sim.md`, `docs/final_presentation_plan.md`
- `examples/llmservingsim/{probe.py,make_inputs.py,compare_dflash.py}`
- `logs/llmservingsim/`, `results/llmservingsim/` — raw run logs and probe event logs (JSONL)
- `kvdiag/dflash_sim.py`, `kvdiag/dflash_server.py`, `kvdiag/dflash_gh200.py`, `tests/test_dflash_sim.py`
- Upstream source: `~/code/LLMServingSim/serving/core/`

## What a good answer contains

A decision (one of: upstream only, local replay only, a specific hybrid), the division of
responsibility, what must be built before November 30, which claims the chosen setup can and
cannot support in the paper, and the main risk with a fallback. At most 400 words.

Do not edit any file outside `autoresearch/reason-261128/`.
