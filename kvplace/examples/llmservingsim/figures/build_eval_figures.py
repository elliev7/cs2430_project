"""Build the simulator-evaluation figure page from archived probe logs.

    python3 examples/llmservingsim/figures/build_eval_figures.py

Reads results/llmservingsim/*.jsonl|csv and autoresearch/reason-261128/review.json,
writes docs/figures/sim_eval.html.
"""
import csv
import json
from pathlib import Path

from figlib import Plot, Raw, figure, legend, page, svg, table

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "llmservingsim"
OUT = ROOT / "docs" / "figures" / "sim_eval.html"


def events(name):
    return [json.loads(line) for line in open(RES / f"{name}.jsonl")]


def reqs(name):
    return list(csv.DictReader(open(RES / f"{name}.csv")))


def lanes(name):
    """Per request: merged intervals (ms) during which it was a member of a running batch."""
    ev = events(name)
    start, out, pre = {}, {}, []
    for e in ev:
        if e["event"] == "batch":
            start[e["batch"]] = (e["t_ns"], [m["req"] for m in e["members"]])
        elif e["event"] == "batch_done" and e["batch"] in start:
            t0, members = start[e["batch"]]
            for r in members:
                iv = out.setdefault(r, [])
                if iv and t0 - iv[-1][1] < 1e4:
                    iv[-1][1] = e["t_ns"]
                else:
                    iv.append([t0, e["t_ns"]])
        elif e["event"] == "preempt":
            pre.append((e["req"], e["t_ns"] / 1e6))
    return {r: [(a / 1e6, b / 1e6) for a, b in iv] for r, iv in out.items()}, pre


def occupancy(name):
    ev = events(name)
    pool = next(e["pool_blocks"] for e in ev if e["event"] == "allocate")
    return pool, [(e["t_ns"] / 1e6, pool - e["free_blocks"]) for e in ev if e["event"] == "batch"]


def fig_lanes():
    caps = [("512", "Cap 512 blocks"), ("138", "Cap 138 blocks"), ("135", "Cap 135 blocks")]
    ph, body, rows = 96, [], []
    for i, (cap, title) in enumerate(caps):
        iv, pre = lanes(f"two_shared_{cap}")
        last = i == len(caps) - 1
        p = Plot(0, 1500, 0, 2, h=ph + (30 if last else 0), top=22, bottom=18 + (30 if last else 0),
                 left=64, oy=i * ph, yticks=[], xlabel="Simulated time (ms)" if last else "",
                 xticks=None if last else [])
        p.raw(f'<text class="ptitle" x="64" y="{i * ph + 14}">{title}</text>')
        for r, cls, name, y in ((0, "s1", "a1", 1.45), (1, "s2", "a2", 0.55)):
            p.row_label(y, name, 56)
            for a, b in iv.get(r, []):
                p.rect(a, b, y, 16, cls, f"{name}, cap {cap}\nrunning {a:.0f}-{b:.0f} ms")
                rows.append((cap, name, f"{a:.1f}", f"{b:.1f}"))
        for r, t in pre:
            y = 1.45 if r == 0 else 0.55
            p.raw(f'<path class="bar crit" d="M{p.x(t) - 5:.1f},{p.y(y) - 16:.1f}h10l-5,8z" '
                  f'data-tip="a{r + 1} preempted at {t:.0f} ms"/>')
        p.vline(300)
        body.append(p.svg())
    body.append('<text class="note" x="210" y="12">a2 arrives at 300 ms</text>')
    h = ph * 3 + 30
    return figure(
        1, "Request timelines under three GPU KV caps.",
        svg("".join(body), h, label="Running intervals of two requests at three KV caps"),
        "Two requests share a 2,048-token document prefix (128 blocks of 16 tokens). Bars mark the time "
        "each request is a member of a running batch in upstream LLMServingSim; the red marker is the "
        "preemption of a2. With 512 blocks the requests overlap and nothing waits. At 138 and 135 blocks "
        "a one-block allocation fails during decode, a2 is preempted and resumes only after a1 finishes, "
        "so a2 ends at 1,189 ms and 1,416 ms instead of 1,066 ms. Times come from a stand-in profile "
        "(Llama-3.1-8B on RTXPRO6000); block and batch counts do not depend on it.",
        legend([("s1", "a1 running"), ("s2", "a2 running"), ("crit", "preemption")]),
        table(["Cap", "Request", "Start (ms)", "End (ms)"], rows, 2))


def fig_occupancy():
    series = [("512", "s1"), ("138", "s2"), ("135", "s3")]
    p = Plot(0, 1500, 124, 142, h=250, xlabel="Simulated time (ms)", ylabel="Blocks held by requests",
             yticks=[124, 128, 132, 136, 140])
    rows = []
    for cap, cls in series:
        pool, pts = occupancy(f"two_shared_{cap}")
        pts = [(t, u) for t, u in pts if u >= 124]
        p.line(pts, cls, step=True)
        peak = max(u for _, u in pts)
        rows.append((cap, pool, peak, f"{max(t for t, _ in pts):.0f}"))
    p.hline(138, label="cap 138")
    p.hline(135, label="cap 135")
    p.text(1040, 140, "cap 512: peak 140", dy=-6)
    return figure(
        2, "GPU blocks in use over time.",
        svg(p.svg(), 250, label="Blocks in use over time at three caps"),
        "Blocks pinned by running requests, sampled at every scheduled batch. The shared prefix accounts "
        "for 128 blocks held once and referenced twice; each request then adds two question blocks and up "
        "to four output blocks. The unconstrained run peaks at 140 blocks, so caps of 138 and 135 are two "
        "and five blocks short. Upstream reserves only the current sequence length at admission and grows "
        "one block at a time, which is why the shortfall appears mid-decode as a preemption and not as a "
        "refused admission.",
        legend([("s1", "cap 512", "line"), ("s2", "cap 138", "line"), ("s3", "cap 135", "line")]),
        table(["Cap", "Pool blocks", "Peak held", "Last batch (ms)"], rows))


def fig_dflash():
    ev = events("dflash_two_512")
    rounds = [e for e in ev if e["event"] == "verify_round"]
    labels, rows = [], []
    n = len(rounds)
    p = Plot(0, 16, 0, n, h=40 + 30 * n, left=92, right=52, bottom=40, top=8, yticks=[],
             xticks=[0, 4, 8, 12, 16], xlabel="Tokens in the verifier call")
    for i, e in enumerate(rounds):
        y = n - i - 0.5
        commit = e["accepted"] + 1
        width = e["verifier_width"]
        name = f"a{e['req'] + 1} round {e['round'] + 1}"
        p.row_label(y, name, 84)
        p.hbar(y, 0, commit, 16, "s1", f"{name}\ncommitted {commit} of {width}", round_end=commit == width)
        if width > commit:
            p.raw(f'<rect class="bar soft" x="{p.x(commit) + 2:.1f}" y="{p.y(y) - 8:.1f}" '
                  f'width="{p.x(width) - p.x(commit) - 2:.1f}" height="16" rx="3" '
                  f'data-tip="{name}&#10;rejected {width - commit} of {width}"/>')
        p.dot(e["supplied_committed"], y, "s2", f"{name}\nlocal replay commits {e['supplied_committed']}", r=4)
        p.text(width, y, f"{commit}/{width}", cls="val", dx=8, dy=4)
        rows.append((name, width, commit, width - commit, e["supplied_committed"]))
        labels.append(name)
    return figure(
        3, "DFlash verifier rounds: upstream against the local replay.",
        svg(p.svg(), 40 + 30 * n, label="Committed and rejected tokens per verifier round"),
        "Each bar is one verifier call: the committed tokens (one known token plus accepted drafts) and "
        "the rejected remainder of its width. Width is 16 except in a request's final round, which is "
        "shortened to the remaining output. Dots are the committed lengths from the project's CPU replay. "
        "The committed lengths are supplied to both simulators, so agreement on them is by construction; "
        "the independent checks are the verifier width and the target KV length before each call, which "
        "match on all seven rounds.",
        legend([("s1", "committed"), ("soft", "rejected"), ("s2", "local replay", "dot")]),
        table(["Round", "Width", "Committed", "Rejected", "Local replay"], rows))


def fig_ttft():
    def ttft(name):
        return int(reqs(name)[2]["TTFT"]) / 1e6

    bars = [("Prefix resident\non GPU", ttft("evict_recall_512_None"), "s1"),
            ("Evicted, recalled\nfrom host", ttft("evict_recall_138_CPU"), "s3"),
            ("Evicted,\nrecomputed", ttft("evict_recall_138_None"), "s2")]
    p = Plot(0, 3, 0, 100, h=260, ylabel="Time to first token (ms)", xticks=[], bottom=52)
    for i, (name, v, cls) in enumerate(bars):
        p.bar(i + 0.5, v, 24, cls, f"{name.replace(chr(10), ' ')}\n{v:.2f} ms")
        p.text(i + 0.5, v, f"{v:.2f}", cls="val", anchor="middle", dy=-7)
        p.category(i + 0.5, name)
    return figure(
        4, "What an evicted prefix costs the next request.",
        svg(p.svg(), 260, label="Time to first token for three prefix states"),
        "Time to first token of a request whose 2,048-token document prefix is resident, was evicted and "
        "is recalled from the host tier, or was evicted with no host tier. Upstream charges the recall as "
        "one serial transfer ahead of the forward pass: 256 MiB at the configured 256 GB/s adds 1.05 ms. "
        "Recomputing the prefix adds 73.6 ms. The recall happens only at admission or resume, and "
        "upstream's write to the host tier is free, so with a host tier enabled a placement decision costs "
        "about a millisecond in this model.",
        data=table(["State", "TTFT (ms)"], [(n.replace("\n", " "), f"{v:.2f}") for n, v, _ in bars]))


def review_section():
    path = ROOT / "autoresearch" / "reason-261128" / "review.json"
    if not path.exists():
        return ""
    r = json.load(open(path))
    rows = [(c["name"], Raw(c["summary"]), *c["scores"], c["mean"]) for c in r["candidates"]]
    t = table(["Candidate", "Position", *r["judges"], "Mean"], rows, 2)
    split = table(["Paper item", "Produced by"], [(a, Raw(b)) for a, b in r["split"]], 9)
    return (f'<section><h2>Review of the decision</h2><p>{r["intro"]}</p>'
            + figure(1, r["table_title"], t, r["table_caption"], kind="Table")
            + f'<p>{r["outcome"]}</p>'
            + figure(2, "Division of labour in the decision that survived review.", split, r["split_caption"], kind="Table")
            + "<ul>" + "".join(f"<li>{x}</li>" for x in r["audit"]) + "</ul></section>")


def main():
    body = (
        '<header><p class="meta">kvplace · CS243 · figures for the simulation-setup section · November 28, 2026</p>'
        '<h1>Which simulator carries the serving experiment</h1></header>'
        '<p class="lede">Four figures from the half-day evaluation of upstream LLMServingSim, followed by '
        'the outcome of an adversarial review of the decision it led to.</p>'
        '<p class="callout">Every time on this page is a stand-in: upstream ships no Qwen3-8B catalog entry '
        'and no GH200 profile, so the runs use Llama-3.1-8B on RTXPRO6000. Block counts, batch membership '
        'and token accounting are properties of the scheduler and allocator and carry over.</p>'
        '<section><h2>Scheduler and allocator behaviour</h2>' + fig_lanes() + fig_occupancy() + '</section>'
        '<section><h2>Speculative rounds and prefix recall</h2>' + fig_dflash() + fig_ttft() + '</section>'
        + review_section())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page("Simulator Choice Figures", body))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
