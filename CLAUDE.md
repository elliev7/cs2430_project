# Research agenda (read before proposing or running any experiment)

## The question

How should KV cache be transferred between host and GPU memory **for speculative decoding**?
Concretely: when a shared-prefix verifier KV lives in host memory (Grace DRAM over NVLink-C2C on a
GH200, pinned DRAM over PCIe on an L40S/A40), what does reading or moving it cost a DFlash
draft-then-verify round, and how do the properties of speculative decoding change what, when and
how to transfer?

Setup: Qwen3-8B target, DFlash block-16 drafter, long shared document prefixes.

The project is judged on investigating a research gap. The closest prior work is SpecStream
(arXiv 2609.33184); a result that would hold unchanged for ordinary decoding, or that an existing
serving paper already reports, is not a contribution here.

## In-scope test

An experiment is on the agenda only if both hold:

1. **It varies or measures something that exists because of speculative decoding**: the drafter's
   KV, acceptance rate or committed tokens per round, verifier width, committed versus unverified
   KV, or transfer that overlaps drafting or a verification round.
2. **KV transfer is in the measured path**: a host tier or host-resident KV is enabled, and the
   metric moves when the transfer mechanism or link changes.

If the metric could be computed with the drafter deleted, or with no host tier, it fails.

## Known off-agenda directions

These were pursued in November 2026 and judged a drift. Do not extend them without being asked:

- Generic prefix-cache eviction or victim-selection policies (LRU/LFU/GreedyDual variants, hit
  ratio or TTFT on a vLLM-style block pool). See `archive/eviction_study/examples/llmservingsim/`,
  `archive/eviction_study/autoresearch/loop-261128-0400/`.
- Serving-simulator studies of scheduling, admission or preemption with a stand-in model and no
  drafter.
- Disaggregated prefill/decode serving in general.

## Rules that keep work on the agenda

- **No silent substitution.** If a tool, simulator or dataset cannot represent the variable under
  study (transfer, drafter, acceptance), stop and report that. Do not switch to a nearby question
  the tool can answer.
- **A null result is a result.** "Transfer adds no exposed wait in configuration X" is an
  on-agenda finding. Report it with its scope; do not go looking for a different variable that
  moves.
- **Check the goal before any optimisation loop or autoresearch run.** Write down the goal, the
  metric and the fixed configuration, apply the in-scope test to them, and get the user's
  confirmation before the first iteration. A loop optimises whatever scalar it is given.
- **One line per experiment.** Each experiment commit, results row or loop iteration states which
  part of the question it addresses. If that line cannot be written, stop and raise it.
- **Reviews check the agenda.** Any review of a plan, branch or result rates alignment against
  this file, using only this file and the artefacts, not the author's rationale.

# Code and file conventions

## Where new things go

- Library code that a driver or test imports: `kvoffload/`. GPU drivers that write result rows:
  `experiments/`. Cost models and figure builders: `analysis/`. The DFlash CPU simulator:
  `simulator/`. Shell pipelines: `scripts/`. Tests: `tests/`, one `test_<module>.py` per module.
- Add to an existing file when the code belongs to that file's subject. Create a new file only
  for a new subject, and never a second file that overlaps an existing one.
- Everything runs from the repo root as a module (`python -m experiments.run_arms`). No
  `sys.path` edits and no absolute or home-directory paths; build paths from the repo root.
- Archived measurements in `results/<machine>/` are never edited. Fresh runs write to the top
  of `results/`; a person moves them into a machine folder.

## No new Markdown files unless asked

Do not create `.md` files (notes, plans, summaries, reviews, handoffs, changelogs) on your own
initiative. Report in the conversation, or in the commit message. If something must be written
down, add it to the existing document on that subject in `docs/` or to the README. Create a new
document only when the user asks for that document.

## Comments and docstrings

The aim is that anything a reader needs to know is either visible in the code or raised with a
person. A caveat written in a comment is a caveat nobody reviewed.

- Every module, public function and class gets a docstring that describes what it does, its
  inputs and outputs (tensor shapes and units where they apply), and nothing else.
- Keep inline comments to a minimum. Do not use a comment to explain what a name should have
  said: rename the thing. Do not narrate the code or record its history.
- Do not put limitations, workarounds, untested paths, assumptions, TODOs or "status" notes in
  comments or docstrings. State them to the user and in the commit message, and where the code
  can check the assumption, make it check: raise an error with a clear message instead of
  documenting the restriction.
- No silent fallbacks. If a path cannot do what was asked, fail loudly.

## Naming

- Names say what the thing does without a comment. Cache arm names come from
  `kvoffload/arms.py`; add new arms there, named for where the KV lives and how it reaches the
  GPU (as `copy_prefetch` is), never for who wrote them.
- A new result column or CLI flag is named for the quantity it holds, with its unit
  (`tpot_ms`, `h2d_bytes`).

## Before calling a change done

- Run `python -m pytest` from the repo root and say what passed.
- Say plainly what was not run. On a machine without a GPU that is every GPU path, the Triton
  kernel and the shell pipelines.
- Match the existing style: small functions, explicit shapes, no framework-style abstraction.
