"""Check upstream's DFlash rounds (probe log) against the local CPU replay.

    python3 examples/llmservingsim/compare_dflash.py <probe.jsonl> <dflash.json> [<nodraft.log> <draft.log>]

Compares, per request and round: target KV before the verifier call, verifier
width, candidate tokens, committed tokens, rejected candidates. Exits non-zero
on any mismatch.
"""
import json
import re
import sys

from kvdiag.dflash_sim import request_step

PROMPT = 2080


def main():
    events = [json.loads(line) for line in open(sys.argv[1])]
    cfg = json.load(open(sys.argv[2]))
    kv_before = {}
    seen = {}
    for e in events:
        if e["event"] == "batch":
            for m in e["members"]:
                if m["draft_tokens"]:
                    k = seen.get(m["req"], 0)
                    seen[m["req"]] = k + 1
                    kv_before[(m["req"], k)] = (m["kv_before"], m["tokens"])
    rounds = {(e["req"], e["round"]): e for e in events if e["event"] == "verify_round"}
    bad = 0
    print("req round | kv_before width cand commit reject | upstream: kv_before width cand commit reject")
    for rid, lengths in cfg["acceptance_lengths"].items():
        out = 1
        limit = cfg["output_limit"][rid]
        for k, produced in enumerate(lengths):
            local = request_step(rid, PROMPT, out, limit, 16, produced,
                                 ends_trace=k + 1 == len(lengths))
            up = rounds.get((int(rid), k))
            sched = kv_before.get((int(rid), k))
            if up is None or sched is None:
                print(f"{rid} {k}: missing upstream round")
                bad += 1
                out += produced
                continue
            a = (local.target_before, local.query_tokens, local.candidate_tokens,
                 local.committed_tokens, local.query_tokens - local.committed_tokens)
            b = (sched[0], sched[1], up["draft_tokens"], up["accepted"] + 1, up["rejected"])
            ok = a == b
            bad += not ok
            print(f"{rid:>3} {k:>5} | {a[0]:>9} {a[1]:>5} {a[2]:>4} {a[3]:>6} {a[4]:>6} | "
                  f"{b[0]:>19} {b[1]:>5} {b[2]:>4} {b[3]:>6} {b[4]:>6}  {'ok' if ok else 'MISMATCH'}")
            out += produced
        print(f"    request {rid}: {out} output tokens (limit {limit})")
    drafts = [e for e in events if e["event"] == "draft_charged"]
    verify_batches = sum(1 for e in events if e["event"] == "batch"
                         and any(m["draft_tokens"] for m in e["members"]))
    charged = sum(e["draft_ms"] for e in drafts)
    print(f"verifier batches {verify_batches}, draft charges {len(drafts)}, charged {charged} ms")
    bad += verify_batches != len(drafts)
    if len(sys.argv) > 4:
        lat = [float(re.search(r"Total latency \(s\):\s+([\d.]+)", open(p).read()).group(1))
               for p in sys.argv[3:5]]
        print(f"upstream total latency {lat[0]} s without draft row, {lat[1]} s with: "
              f"+{(lat[1] - lat[0]) * 1e3:.0f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
