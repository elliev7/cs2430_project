"""Build the eviction-policy study page from the sweep results.

    python3 examples/llmservingsim/figures/build_policy_figures.py

Reads results/llmservingsim/policies/{e1_capacity,e2_workload,e3_host}.jsonl and the
autoresearch loop log; writes docs/figures/eviction_study.html.
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from figlib import Plot, Raw, figure, legend, page, svg, table

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "llmservingsim" / "policies"
LOOP = ROOT / "autoresearch" / "loop-261128-0400" / "loop-results.tsv"
OUT = ROOT / "docs" / "figures" / "eviction_study.html"
TOTAL_BLOCKS = 3072

NAMES = {
    "upstream": ("vLLM free-queue LRU", "neutral"),
    "lfu": ("LFU by document", "s1"),
    "gdsf": ("GreedyDual frequency (PGDSF style)", "s1"),
    "cost_idle": ("Cost / idle, tail only (Pensieve style)", "s1"),
    "cost_idle_hole": ("Cost / idle, any block (RandomCompute style)", "s1"),
    "reuse_prob": ("Reuse probability, head priority", "s1"),
    "slru": ("One-hit demotion (S3-FIFO style)", "s1"),
    "candidate": ("Sharing-aware (this work)", "s2"),
    "host_first": ("Host-backed first (this work)", "s2"),
    "oracle": ("Belady oracle", "s3"),
}
KEY = [("neutral", "engine default"), ("s1", "published rule, re-implemented"),
       ("s2", "this work"), ("s3", "oracle bound")]


CONFIG_KEYS = ("policy", "seed", "cap", "alpha", "shift", "link", "host_gb", "docs", "n", "rate")
SEEDS = {11, 12, 13, 14, 15}
REQUESTS = 600


def load(name):
    """Rows of one experiment; refuses failed, short or duplicated runs instead of averaging them."""
    with open(RES / f"{name}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    seen = set()
    for r in rows:
        config = tuple(r[k] for k in CONFIG_KEYS)
        if r["exit"] != 0 or r["finished"] != r["n"] or config in seen:
            raise ValueError(f"{name}: failed, short or duplicate run {config}")
        seen.add(config)
    return rows


def agg(rows, keys, field, seeds=SEEDS, requests=REQUESTS):
    g = defaultdict(dict)
    for r in rows:
        if r["n"] != requests:
            raise ValueError(f"expected {requests}-request runs, got {r['n']}")
        g[tuple(r[k] for k in keys)][r["seed"]] = r[field]
    for k, by_seed in g.items():
        if set(by_seed) != seeds:
            raise ValueError(f"{k}: seeds {sorted(by_seed)}, expected {sorted(seeds)}")
    return {k: (statistics.fmean(v.values()), min(v.values()), max(v.values()), len(v))
            for k, v in g.items()}


def hbar_chart(items, xmax, xlabel, unit="", digits=1, label="", xmin=0):
    """items: [(name, cls, mean, lo, hi)] drawn top to bottom."""
    n = len(items)
    h = 46 + 26 * n
    p = Plot(xmin, xmax, 0, n, h=h, left=268, right=58, top=6, bottom=40, yticks=[], xlabel=xlabel)
    for i, (name, cls, m, lo, hi) in enumerate(items):
        y = n - i - 0.5
        p.row_label(y, name, 260, muted=False)
        p.hbar(y, xmin, m, 14, cls, f"{name}\nmean {m:.{digits}f}{unit}, range {lo:.{digits}f}-{hi:.{digits}f} over seeds")
        p.raw(f'<line style="stroke:var(--ink);stroke-width:1.5" x1="{p.x(lo):.1f}" x2="{p.x(hi):.1f}" y1="{p.y(y):.1f}" y2="{p.y(y):.1f}"/>')
        p.text(hi, y, f"{m:.{digits}f}{unit}", cls="val", dx=8, dy=4)
    return svg(p.svg(), h, label=label)


def fig_hit(e1, n):
    a = agg([r for r in e1 if r["cap"] == 640], ["policy"], "gpu_hit")
    order = sorted(a, key=lambda k: -a[k][0])
    items = [(NAMES[k[0]][0], NAMES[k[0]][1], a[k][0] * 100, a[k][1] * 100, a[k][2] * 100) for k in order]
    base, ours, orc = a[("upstream",)][0], a[("candidate",)][0], a[("oracle",)][0]
    best_pub = max((a[k][0], k[0]) for k in a if NAMES[k[0]][1] == "s1")
    cap = (f"Share of prompt tokens served from KV already on the GPU, for a pool of 640 blocks "
           f"(21% of the KV of all 24 documents) and no host tier. Bars are means over five held-out "
           f"seeds of 600 requests; the line on each bar spans the seeds. The engine default reaches "
           f"{base * 100:.1f}%, the best re-implemented published rule ({NAMES[best_pub[1]][0]}) "
           f"{best_pub[0] * 100:.1f}%, the sharing-aware rule {ours * 100:.1f}%, and an oracle with the "
           f"future trace {orc * 100:.1f}%. The sharing-aware rule closes "
           f"{(ours - base) / (orc - base) * 100:.0f}% of the gap between the default and the oracle. "
           f"Scoring any block by cost over idle time, as gap-tolerant systems do, reaches "
           f"{a[('cost_idle_hole',)][0] * 100:.1f}% against {a[('cost_idle',)][0] * 100:.1f}% for the same "
           f"score restricted to tails, because a hole in a chained-hash prefix strands every block behind it.")
    data = table(["Policy", "Mean (%)", "Min", "Max"], [(i[0], f"{i[2]:.1f}", f"{i[3]:.1f}", f"{i[4]:.1f}") for i in items])
    return figure(n, "GPU prefix hit ratio by eviction policy.",
                  hbar_chart(items, 65, "Prompt tokens served from GPU-resident KV (%)", "%", label="Hit ratio by policy"),
                  cap, legend(KEY), data)


def fig_capacity(e1, n):
    a = agg(e1, ["policy", "cap"], "gpu_hit")
    caps = sorted({k[1] for k in a})
    show = [("upstream", "neutral"), ("lfu", "s1"), ("candidate", "s2"), ("oracle", "s3")]
    p = Plot(caps[0] / TOTAL_BLOCKS * 100 - 3, caps[-1] / TOTAL_BLOCKS * 100 + 12, 0, 100, h=280,
             xlabel="GPU pool size (% of the KV of all documents)", ylabel="GPU prefix hit ratio (%)",
             xticks=[(c / TOTAL_BLOCKS * 100, f"{c / TOTAL_BLOCKS * 100:.0f}%") for c in caps])
    rows, ends = [], []
    for pol, cls in show:
        pts = [(c / TOTAL_BLOCKS * 100, a[(pol, c)][0] * 100) for c in caps if (pol, c) in a]
        p.line(pts, cls)
        for x, y in pts:
            p.dot(x, y, cls, f"{NAMES[pol][0]}\npool {x:.0f}% of corpus: {y:.1f}%")
        ends.append((pts[-1][1], pts[-1][0], NAMES[pol][0]))
        rows.append((NAMES[pol][0], *[f"{y:.1f}" for _, y in pts]))
    prev = None
    for y, x, name in sorted(ends, reverse=True):
        yy = y if prev is None or prev - y >= 5 else prev - 5
        p.text(x, yy, name.split(" (")[0], dx=10, dy=4)
        prev = yy
    g = lambda pol, c: a[(pol, c)][0] * 100
    lo, hi = caps[0], caps[-1]
    gaps = ", ".join(f"{g('candidate', c) - g('upstream', c):.1f}" for c in caps)
    cap = (f"The same workload at four pool sizes, five seeds each. The sharing-aware rule has the highest "
           f"mean hit ratio of the online policies at every size; its lead over the engine default is "
           f"{gaps} points from the smallest pool to the largest. At the smallest pool it is "
           f"indistinguishable from LFU by document ({g('candidate', lo):.1f}% against {g('lfu', lo):.1f}%). "
           f"LFU alone does not hold up as the pool grows: at half the corpus it falls below the engine "
           f"default ({g('lfu', hi):.1f}% against {g('upstream', hi):.1f}%). The distance to the oracle "
           f"grows with pool size, from {g('oracle', lo) - g('candidate', lo):.1f} to "
           f"{g('oracle', hi) - g('candidate', hi):.1f} points.")
    return figure(n, "Hit ratio against GPU pool size.",
                  svg(p.svg(), 280, label="Hit ratio versus pool size"),
                  cap,
                  legend([(c, NAMES[pol][0], "line") for pol, c in show]),
                  table(["Policy", *[f"{c} blocks (%)" for c in caps]], rows))


def fig_ttft(e1, n):
    rows = [r for r in e1 if r["cap"] == 640]
    m, q = agg(rows, ["policy"], "ttft_mean"), agg(rows, ["policy"], "ttft_p95")
    order = sorted(m, key=lambda k: m[k][0])
    W2 = 332
    body, data = [], []
    for j, (title, a) in enumerate((("Mean TTFT (ms)", m), ("95th-percentile TTFT (ms)", q))):
        hi = max(v[2] for v in a.values()) * 1.18
        npol = len(order)
        p = Plot(0, hi, 0, npol, h=40 + 24 * npol, w=W2 + (190 if j == 0 else 0), ox=0 if j == 0 else W2 + 190 + 16,
                 left=190 if j == 0 else 8, right=44, top=22, bottom=18, yticks=[], xticks=[])
        p.raw(f'<text class="ptitle" x="{p.ox + p.l}" y="14">{title}</text>')
        for i, k in enumerate(order):
            y = npol - i - 0.5
            if j == 0:
                short = NAMES[k[0]][0].split(" (")[0]
                p.row_label(y, short, 182, muted=False)
            p.hbar(y, 0, a[k][0], 12, NAMES[k[0]][1], f"{NAMES[k[0]][0]}\n{title}: {a[k][0]:.1f} (range {a[k][1]:.1f}-{a[k][2]:.1f})")
            p.text(a[k][0], y, f"{a[k][0]:.0f}", cls="val", dx=6, dy=4)
        body.append(p.svg())
    for k in order:
        data.append((NAMES[k[0]][0], f"{m[k][0]:.1f}", f"{q[k][0]:.1f}"))
    base, ours = m[("upstream",)][0], m[("candidate",)][0]
    return figure(n, "Time to first token under each policy (stand-in timing).",
                  svg("".join(body), 40 + 24 * len(order), w=W2 * 2 + 190 + 16, label="Mean and p95 TTFT by policy"),
                  f"Mean and 95th-percentile time to first token for the runs of Figure 1. The sharing-aware "
                  f"rule lowers the mean from {base:.0f} ms to {ours:.0f} ms ({(1 - ours / base) * 100:.1f}%). "
                  "These times use upstream's Llama-3.1-8B on RTXPRO6000 profile and an assumed 8 to 10 ms "
                  "draft pass, so they rank the policies and should not be read as Qwen3-8B on GH200 latencies.",
                  legend(KEY), table(["Policy", "Mean TTFT (ms)", "p95 TTFT (ms)"], data))


def grouped_bars(groups, show, field, colors, ymax, height, ylabel, width, pitch, scale=1, unit="%"):
    """groups: [(name, rows)]; one bar per policy in `show` within each group."""
    p = Plot(0, len(groups), 0, ymax, h=height, ylabel=ylabel, xticks=[], bottom=54)
    data = []
    for gi, (gname, rows) in enumerate(groups):
        a = agg(rows, ["policy"], field)
        flat = gname.replace("\n", " ")
        p.category(gi + 0.5, gname)
        vals = []
        for bi, pol in enumerate(show):
            if (pol,) not in a:
                vals.append("")
                continue
            mean, lo, hi, _ = (v * scale for v in a[(pol,)])
            cx = gi + 0.5 + (bi - (len(show) - 1) / 2) * pitch
            p.bar(cx, mean, width, colors[pol], f"{flat}\n{NAMES[pol][0]}: {mean:.1f}{unit}")
            p.whisker(cx, lo, hi)
            vals.append(f"{mean:.1f}")
        data.append((flat, *vals))
    return (svg(p.svg(), height, label=f"{ylabel} by configuration and policy"),
            table(["Configuration", *[NAMES[s][0] for s in show]], data))


def fig_workload(e1, e2, n):
    groups = [("Zipf 0.6", [r for r in e2 if r["alpha"] == 0.6 and not r["shift"]]),
              ("Zipf 0.9", [r for r in e1 if r["cap"] == 640]),
              ("Zipf 1.2", [r for r in e2 if r["alpha"] == 1.2 and not r["shift"]]),
              ("Zipf 0.9, popularity\nshifts midway", [r for r in e2 if r["shift"]])]
    show = ["upstream", "lfu", "candidate", "oracle"]
    colors = {s: NAMES[s][1] for s in show}
    chart, data = grouped_bars(groups, show, "gpu_hit", colors, 100, 290, "GPU prefix hit ratio (%)",
                               20, 0.17, scale=100)
    leads = []
    for gname, rows in groups:
        a = agg(rows, ["policy"], "gpu_hit")
        rival = max((k[0] for k in a if k[0] not in ("candidate", "oracle")), key=lambda pol: a[(pol,)][0])
        leads.append(((a[("candidate",)][0] - a[(rival,)][0]) * 100, gname.replace("\n", " "), rival))
    margins = "Its lead over the best other online rule is " + "; ".join(
        f"{lead:.1f} points at {gname} (over {NAMES[rival][0]})" for lead, gname, rival in leads) + "."
    return figure(n, "Sensitivity to document popularity.", chart,
                  "Hit ratio at 640 blocks as the popularity skew changes and when the popular set rotates "
                  "halfway through the trace. Within each group the bars are, left to right, the engine "
                  "default, LFU by document, the sharing-aware rule and the oracle; lines span five seeds. "
                  "The sharing-aware rule leads the online policies in all four settings. " + margins,
                  legend([(colors[s], NAMES[s][0]) for s in show]), data)


def fig_host(e1, e3, n):
    show = ["upstream", "lfu", "candidate", "host_first", "oracle"]
    colors = {"upstream": "neutral", "lfu": "s1", "candidate": "s2", "host_first": "s4", "oracle": "s3"}
    groups = [("No host tier", [r for r in e1 if r["cap"] == 640])]
    for link, lname in (("pcie", "PCIe 13.5 GB/s"), ("nvlink", "NVLink-C2C 341 GB/s")):
        for gb, gname in ((2.0, "2 GB host"), (512.0, "512 GB host")):
            groups.append((f"{lname}\n{gname}", [r for r in e3 if r["link"] == link and r["host_gb"] == gb]))
    ymax = max(r["ttft_mean"] for _, rows in groups for r in rows) * 1.1
    chart, data = grouped_bars(groups, show, "ttft_mean", colors, ymax, 300, "Mean TTFT (ms, stand-in)",
                               14, 0.15, unit=" ms")
    return figure(n, "The host tier shrinks what an eviction policy can change.", chart,
                  "Mean time to first token at 640 GPU blocks with an inclusive host tier that evicted "
                  "prefixes are recalled from. A 2 GB host tier holds about a quarter of the corpus; 512 GB "
                  "holds all of it. The oracle here maximises GPU hits and ignores host copies, so with a host "
                  "tier it is a reference point and not a bound. With the whole corpus on the host and a 341 GB/s "
                  "link, every policy, the oracle included, lands on the same latency: a recall costs about a millisecond in "
                  "upstream's model, so which prefix stays on the GPU stops mattering. Policy differences "
                  "return when the host tier is small or the link is slow. Preferring victims that already "
                  "have a host copy, the rule aimed at the recall-against-recompute gap, did not help: it "
                  "is no better than LFU or the sharing-aware rule in any configuration. Upstream charges the recall "
                  "serially at admission and its host writes are free; both favour the host tier.",
                  legend([(colors[s], NAMES[s][0]) for s in show]), data)


def fig_loop(n):
    rows = []
    for line in open(LOOP):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 9 and f[0].isdigit():
            rows.append(dict(it=int(f[0]), metric=float(f[3]), status=f[7], desc=f[8]))
        elif len(f) >= 9 and f[0] in ("fork-1", "fork-2"):
            rows.append(dict(it=None, label="random" if f[0] == "fork-1" else "guided",
                             metric=float(f[3]), status="keep" if f[0] == "fork-2" else "fork", desc=f[8]))
    x = 0
    for r in rows:
        r["x"] = x
        x += 1
    vals = [r["metric"] for r in rows if r["metric"]]
    oracle = agg(load("dev_oracle"), ["policy"], "ttft_mean", seeds={1, 2, 3})[("oracle",)][0]
    p = Plot(-0.5, len(rows) - 0.5, math.floor(oracle / 10) * 10, max(vals) + 3, h=270, ylabel="Mean TTFT on dev seeds (ms)",
             xticks=[(r["x"], str(r["it"]) if r["it"] is not None else r["label"]) for r in rows],
             xlabel="Loop iteration")
    best, path = None, []
    for r in rows:
        if r["metric"] is None:
            continue
        kept = r["status"] in ("baseline", "keep") or (r["status"].startswith("fork") and best and r["metric"] < best)
        if r["status"] in ("baseline", "keep") and (best is None or r["metric"] < best):
            best = r["metric"]
        path.append((r["x"], best))
        p.dot(r["x"], r["metric"], "s2" if r["status"] in ("baseline", "keep") else "neutral",
              f"{r['status']}: {r['metric']:.1f} ms\n{r['desc']}")
    p.line(path, "s2", step=True)
    p.hline(oracle, label=f"oracle {oracle:.1f}")
    data = table(["Iteration", "Metric (ms)", "Status", "Change"],
                 [(r["it"] if r["it"] is not None else "fork: " + r["label"], f"{r['metric']:.1f}" if r["metric"] else "", r["status"], r["desc"]) for r in rows], 1)
    return figure(n, "The search that produced the sharing-aware rule.",
                  svg(p.svg(), 270, label="Loop metric by iteration"),
                  "Each point is one change to the eviction key, scored by mean TTFT over three development "
                  "seeds; orange points were kept and grey points reverted or not selected. The step line is "
                  "the best rule so far, and the horizontal line is the oracle on the same seeds. After two "
                  "consecutive discards the loop forked two fresh-context branches from the incumbent, one "
                  "free to try anything and one given a specific hypothesis; the guided branch won and was "
                  "merged. The three changes tried after it were all discarded, so the search stopped "
                  "improving well short of the oracle. Figures 1 to 5 use five different seeds, so the "
                  "reported gains are not tuned to the data they are measured on.",
                  legend([("s2", "kept", "dot"), ("neutral", "discarded or not selected", "dot")]), data)


def main():
    e1, e2, e3 = load("e1_capacity"), load("e2_workload"), load("e3_host")
    text = json.load(open(Path(__file__).with_name("policy_text.json")))
    lit = table(["System", "Unit", "Victim rule", "Fate of evicted KV"], [tuple(Raw(c) for c in r) for r in text["literature"]], 9)
    pol = table(["Policy", "Eviction key (lowest first)", "Derived from"], [tuple(Raw(c) for c in r) for r in text["policies"]], 9)
    body = (
        '<header><p class="meta">kvplace · CS243 · KV eviction study on upstream LLMServingSim · November 28, 2026</p>'
        '<h1>Which prefix to evict when documents are shared</h1></header>'
        f'<p class="lede">{text["lede"]}</p><p class="callout">{text["callout"]}</p>'
        '<section><h2>How existing systems choose a victim</h2>'
        f'<p>{text["lit_intro"]}</p>'
        + figure(1, "Eviction and cache-state management in published systems.", lit, text["lit_caption"], kind="Table")
        + "<h3>Gaps this study targets</h3><ul>" + "".join(f"<li>{g}</li>" for g in text["gaps"]) + "</ul></section>"
        '<section><h2>Setup</h2>' + "".join(f"<p>{x}</p>" for x in text["setup"])
        + figure(2, "Policies compared.", pol, text["pol_caption"], kind="Table") + "</section>"
        '<section><h2>Results without a host tier</h2>' + fig_hit(e1, 1) + fig_capacity(e1, 2) + fig_ttft(e1, 3)
        + fig_workload(e1, e2, 4) + "</section>"
        '<section><h2>Results with a host tier</h2>' + fig_host(e1, e3, 5) + "</section>"
        '<section><h2>How the rule was found</h2>' + fig_loop(6) + "</section>"
        '<section><h2>Limits</h2><ul>' + "".join(f"<li>{x}</li>" for x in text["limits"]) + "</ul></section>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page("KV Eviction Study", body))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
