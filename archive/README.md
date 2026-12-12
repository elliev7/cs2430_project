# Archive

Work that is finished and off the current research agenda (see `/CLAUDE.md`). Nothing here is
imported by the live code, and it is not maintained.

## eviction_study/

The November 2026 study of prefix-cache eviction policies on upstream LLMServingSim: policy
harness, tests, results, logs, the simulator evaluation write-up and the autoresearch records.
It was judged a drift from the project question because it has no drafter in the metric and no
KV transfer in the measured path. The slide deck in `docs/slides/` still cites its results.

Its folder layout is unchanged from when it was written, so relative paths inside it resolve.
Run its tests from inside the folder:

    cd archive/eviction_study && ../../.venv/bin/python -m pytest tests -c /dev/null --rootdir .

`examples/llmservingsim/compare_dflash.py` imports the DFlash replay, which now lives in
`simulator/`; run it from the repo root with `kvdiag.dflash_sim` changed to `simulator.dflash_sim`.
Running the harness itself needs a separate checkout of casys-kaist/LLMServingSim.
