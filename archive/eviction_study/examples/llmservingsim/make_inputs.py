"""Write the shared-prefix probe inputs into an upstream LLMServingSim checkout.

    python3 examples/llmservingsim/make_inputs.py /path/to/LLMServingSim

Traces: two requests on one 2048-token document, a third on a second document, a
DFlash accounting pair, and an evict-then-recall sequence. Caps are in 2 MiB blocks.
"""
import json
import sys
from pathlib import Path

import simconfig as cfg

PREFIX_TOKENS = 2048
OUTPUT_TOKENS = 64
CAPS = (512, 138, 135)
DFLASH = {
    "output_limit": {"0": 24, "1": 10},
    "acceptance_lengths": {"0": [5, 1, 16, 1], "1": [3, 3, 3]},
    "draft_ms": cfg.DRAFT_MS,
    "draft_kv_bytes_per_token": cfg.DRAFT_KV_BYTES_PER_TOKEN,
}


def request(doc, question, arrival_ms, output_tokens=OUTPUT_TOKENS):
    doc_start, private_start = doc * 100_000, question * 1_000_000
    return {
        "input_toks": PREFIX_TOKENS + cfg.QUESTION_TOKENS,
        "output_toks": output_tokens,
        "arrival_time_ns": int(arrival_ms * 1e6),
        "input_tok_ids": list(range(doc_start, doc_start + PREFIX_TOKENS))
        + list(range(private_start, private_start + cfg.QUESTION_TOKENS)),
        "output_tok_ids": list(range(private_start + 500_000, private_start + 500_000 + output_tokens)),
    }


def traces():
    two = [request(1, 1, 0), request(1, 2, 300)]
    return {
        "two_shared": two,
        "three_docs": two + [request(2, 3, 600)],
        "dflash_two": [request(1, 1, 0, 24), request(1, 2, 1, 10)],
        "evict_recall": [request(1, 1, 0), request(2, 3, 1500), request(1, 2, 3000)],
    }


def main():
    root = Path(sys.argv[1])
    work = root / "workloads" / "kvplace"
    work.mkdir(parents=True, exist_ok=True)
    (work / "dflash_two.json").write_text(json.dumps(DFLASH, indent=2))
    for name, rows in traces().items():
        (work / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for blocks in CAPS:
        path = root / "configs" / "cluster" / f"kvplace_{blocks}blocks.json"
        path.write_text(json.dumps(cfg.cluster(blocks), indent=2))
    print("wrote", work, "and configs/cluster/kvplace_{512,138,135}blocks.json")


if __name__ == "__main__":
    main()
