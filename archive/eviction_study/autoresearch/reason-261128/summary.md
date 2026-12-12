# Reason summary: simulation setup decision

Mode: convergent, 3 judges, Convergence 2, Iterations 2. Status: BOUNDED (2 rounds, incumbent changed in round 2).

| Round | Winner | Vote | Decision |
|---|---|---|---|
| 1 | Candidate-AB | 3-0 | Hybrid split by unit: kvdiag for every time/byte, upstream for block and token counts |
| 2 | Candidate-AB (round 2) | 3-0 | Hybrid split by question: upstream policy_bench for policy hit ratios and preemptions; kvdiag for batch-one step and recall cost |

Final decision: `candidate-AB-round2.md`. The original decision (use upstream for the serving experiment) was ranked last by all three judges in round 1.

Key insights
- The evaluation's numbers reproduce from raw logs; one discrepancy (1984 vs 2048 recalled tokens).
- The handoff test was a capability checklist; the four criteria were never shown in one run.
- The local replay cannot rank placements: static tiers, serialised requests, and an unmeasured batch-two factor k that flips the ordering near k=1.85.
- Upstream's host tier is nearly free (free write-through, ~1 ms recall), so with a host tier placement gives little signal.
- Judge agreement: 6 of 6 first-place votes for the synthesized candidate across both rounds.

Files: critique-round{1,2}.md, candidate-*-round{1,2}.md, r{1,2}-judge*/verdict.md, r{1,2}-label-key.tsv, reason-results.tsv.
