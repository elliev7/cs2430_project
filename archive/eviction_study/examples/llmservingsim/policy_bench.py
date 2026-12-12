"""Eviction-policy benchmark on upstream LLMServingSim (document-QA workload, DFlash rounds).

    python3 examples/llmservingsim/policy_bench.py run --policies upstream,lfu,candidate \
        --seeds 1,2,3 --cap 640 --host none --out results/llmservingsim/policies/dev.jsonl
    python3 examples/llmservingsim/policy_bench.py metric --policies candidate --seeds 1,2,3 --n 600

`run` appends one JSON row per (policy, seed, configuration) to --out. `metric` prints the
mean TTFT in ms over all runs, or "nan" if any run failed or dropped requests.
"""
import argparse
import concurrent.futures as cf
import csv
import dataclasses
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
from pathlib import Path

import simconfig as cfg

HERE = Path(__file__).resolve().parent
CONTAINER = "servingsim_docker"
DOCKER_CONTEXT = "orbstack"
TIMEOUT_S = 600
ATTEMPTS = 3
TIMEOUT_EXITS = (124, 137)
UNREADABLE_EXIT = -1
INCOMPLETE_EXIT = -2
WORKLOAD_DIR = "workloads/kvplace"
OUTPUT_DIR = "outputs/kvplace/pol"
BLOCK_BYTES = cfg.TARGET_BLOCK_BYTES + cfg.DRAFT_KV_BYTES_PER_TOKEN * cfg.BLOCK_TOKENS
DOC_TOKENS = (1024, 2048, 2048, 3072)
OUTPUT_TOKENS = (48, 64, 96)
ROUND_WIDTH = 16
TOKEN_ACCEPTANCE = 0.85
LINK_GBPS = {"none": None, "nvlink": 341, "pcie": 13.5}
MS = 1e6


def sample_rounds(rng, output_tokens):
    """Committed tokens per verifier round for the tokens after the first."""
    left, rounds = output_tokens - 1, []
    while left > 0:
        committed = 1
        while committed < ROUND_WIDTH and rng.random() < TOKEN_ACCEPTANCE:
            committed += 1
        committed = min(committed, left)
        rounds.append(committed)
        left -= committed
    return rounds


@dataclasses.dataclass(frozen=True)
class Workload:
    seed: int
    docs: int = 24
    n: int = 300
    alpha: float = 0.9
    rate: float = 4.0
    shift: bool = False

    @property
    def tag(self):
        return (f"s{self.seed}_d{self.docs}_n{self.n}_a{self.alpha}_r{self.rate}"
                + ("_shift" if self.shift else ""))

    def params(self):
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "seed"}

    def generate(self):
        rng = random.Random(self.seed)
        sizes = [DOC_TOKENS[i % len(DOC_TOKENS)] for i in range(self.docs)]
        rng.shuffle(sizes)
        weights = [1 / (rank + 1) ** self.alpha for rank in range(self.docs)]
        by_rank = list(range(self.docs))
        rng.shuffle(by_rank)
        shifted = by_rank[self.docs // 2:] + by_rank[:self.docs // 2]
        rows, rounds, t = [], {}, 0.0
        for i in range(self.n):
            t += rng.expovariate(self.rate)
            ranking = shifted if self.shift and i >= self.n // 2 else by_rank
            doc = ranking[rng.choices(range(self.docs), weights)[0]]
            out = rng.choice(OUTPUT_TOKENS)
            doc_start = (doc + 1) * 100_000
            private_start = 10_000_000 + i * 1000
            rows.append({
                "input_toks": sizes[doc] + cfg.QUESTION_TOKENS, "output_toks": out,
                "arrival_time_ns": int(t * 1e9),
                "input_tok_ids": list(range(doc_start, doc_start + sizes[doc]))
                + list(range(private_start, private_start + cfg.QUESTION_TOKENS)),
                "output_tok_ids": list(range(private_start + 500, private_start + 500 + out)),
                "doc": doc,
            })
            rounds[str(i)] = sample_rounds(rng, out)
        return rows, rounds


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_inputs(workload, cap, link, host_gb):
    rows, rounds = workload.generate()
    stem = cfg.UPSTREAM / WORKLOAD_DIR / f"pol_{workload.tag}"
    write_atomic(stem.with_suffix(".jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    write_atomic(stem.with_suffix(".json"), json.dumps(
        {"acceptance_lengths": rounds, "draft_ms": cfg.DRAFT_MS,
         "draft_kv_bytes_per_token": cfg.DRAFT_KV_BYTES_PER_TOKEN}))
    cluster_name = f"kvpol_{cap}_{link}_{host_gb}.json"
    write_atomic(cfg.UPSTREAM / "configs" / "cluster" / cluster_name, json.dumps(
        cfg.cluster(cap, BLOCK_BYTES, host_gb, LINK_GBPS[link] or cfg.DEFAULT_HOST_GBPS)))
    return cluster_name


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))]


def docker_command(policy, workload, cluster_name, link, out, run_id):
    inputs = f"{WORKLOAD_DIR}/pol_{workload.tag}"
    env = {"KVPOL_POLICY": policy, "KVPOL_OUT": f"{out}.stats.json",
           "KVPROBE_OUT": f"{out}.jsonl", "KVPROBE_DFLASH": f"{inputs}.json"}
    args = ["--cluster-config", f"configs/cluster/{cluster_name}",
            "--block-size", str(cfg.BLOCK_TOKENS), "--dataset", f"{inputs}.jsonl",
            "--output", f"{out}.csv", "--num-reqs", str(workload.n),
            "--num-speculative-tokens", str(ROUND_WIDTH - 1), "--spec-acceptance-rate", "0.2",
            "--run-id", run_id]
    if link != "none":
        args += ["--prefix-storage", "CPU"]
    flags = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
    return ["docker", "--context", DOCKER_CONTEXT, "exec", "-i", *flags, CONTAINER,
            "timeout", str(TIMEOUT_S), "python", "-", *args]


def summarize(base):
    with open(f"{base}.csv") as f:
        reqs = list(csv.DictReader(f))
    with open(f"{base}.stats.json") as f:
        stats = json.load(f)
    with open(f"{base}.jsonl") as f:
        events = [json.loads(line) for line in f]
    del stats["policy"]

    def ms(column):
        return [int(r[column]) / MS for r in reqs]

    ttft, latency = ms("TTFT"), ms("latency")
    return dict(
        finished=len(reqs), ttft_mean=statistics.fmean(ttft), ttft_p50=percentile(ttft, 50),
        ttft_p95=percentile(ttft, 95), latency_mean=statistics.fmean(latency),
        latency_p95=percentile(latency, 95), queue_mean=statistics.fmean(ms("queuing_delay")),
        makespan_ms=max(ms("end_time")),
        preemptions=sum(e["event"] == "preempt" for e in events),
        deferrals=sum(e["event"] == "admission_deferred" for e in events),
        verify_rounds=sum(e["event"] == "verify_round" for e in events),
        off_trace_rounds=sum(e.get("off_trace", False) for e in events),
        kv_load_bytes=sum(e.get("kv_load_bytes") or 0 for e in events if e["event"] == "batch"),
        pool_blocks=next(e["pool_blocks"] for e in events if e["event"] == "allocate"),
        **stats,
        gpu_hit=stats["gpu_hit_tokens"] / stats["prompt_tokens"],
        host_hit=stats["host_hit_tokens"] / stats["prompt_tokens"])


def run_one(policy, workload, cap, link, host_gb):
    cluster_name = write_inputs(workload, cap, link, host_gb)
    run_id = f"{policy}_{workload.tag}_{cap}_{link}_{host_gb}" + os.environ.get("KVPOL_TAG", "")
    out = f"{OUTPUT_DIR}/{run_id}"
    script = (HERE / "policies.py").read_text() + "\n" + (HERE / "probe.py").read_text()
    command = docker_command(policy, workload, cluster_name, link, out, run_id)
    for attempt in range(1, ATTEMPTS + 1):
        proc = subprocess.run(command, input=script, capture_output=True, text=True, cwd=cfg.UPSTREAM)
        if proc.returncode not in TIMEOUT_EXITS:
            break
    row = dict(policy=policy, seed=workload.seed, cap=cap, link=link, host_gb=host_gb,
               **workload.params(), exit=proc.returncode, attempts=attempt)
    if proc.returncode != 0:
        row["error"] = (proc.stderr or proc.stdout)[-400:]
        return row
    base = cfg.UPSTREAM / out
    try:
        row.update(summarize(base))
    except (OSError, KeyError, ValueError, StopIteration, ZeroDivisionError) as e:
        row.update(exit=UNREADABLE_EXIT, error=f"unreadable output: {e!r}")
        return row
    if row["finished"] != workload.n or row["off_trace_rounds"]:
        row.update(exit=INCOMPLETE_EXIT, error="dropped requests or rounds off the supplied trace")
    os.remove(f"{base}.jsonl")
    return row


def describe(row):
    head = f"{row['policy']} {row['seed']} {row['cap']} {row['link']}"
    if row["exit"]:
        return f"{head} ERR {row.get('error', '')[-200:]}"
    return (f"{head} ttft {row['ttft_mean']:.1f} p95 {row['ttft_p95']:.1f} "
            f"lat {row['latency_mean']:.1f} hit {row['gpu_hit']:.3f}+{row['host_hit']:.3f} "
            f"preempt {row['preemptions']}")


def metric(rows):
    ok = all(r["exit"] == 0 for r in rows)
    return f"{statistics.fmean(r['ttft_mean'] for r in rows):.3f}" if ok else "nan"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "metric"])
    ap.add_argument("--policies", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--cap", default="640")
    ap.add_argument("--host", default="none", help="comma list of none,nvlink,pcie")
    ap.add_argument("--host-gb", default="512")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--docs", type=int, default=24)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def jobs_for(a):
    return [(policy, Workload(int(seed), a.docs, a.n, a.alpha, a.rate, a.shift),
             int(cap), link, float(host_gb))
            for cap in a.cap.split(",") for link in a.host.split(",")
            for host_gb in a.host_gb.split(",") for seed in a.seeds.split(",")
            for policy in a.policies.split(",")]


def main():
    a = parse_args()
    out = Path(a.out or os.devnull)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with cf.ThreadPoolExecutor(a.jobs) as pool, open(out, "a") as f:
        for row in pool.map(lambda job: run_one(*job), jobs_for(a)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if a.cmd == "run":
                print(describe(row), flush=True)
    if a.cmd == "metric":
        print(metric(rows))
    sys.exit(any(r["exit"] for r in rows))


if __name__ == "__main__":
    main()
