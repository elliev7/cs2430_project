"""Small SVG chart helpers for the paper-figure pages. No dependencies.

Charts are inline SVG styled by CSS classes (s1..s8 series fills, ink/grid tokens), so
one drawing serves light and dark themes. Captions are HTML, never part of the SVG.
"""
import html
import math

W = 720


def esc(s):
    return html.escape(str(s), quote=True)


def nice_ticks(lo, hi, n=5):
    span = hi - lo or 1
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t, out = math.ceil(lo / step) * step, []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def fmt(v):
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


class Plot:
    """One panel with linear axes. Coordinates are data units; y grows upward."""

    def __init__(self, x0, x1, y0, y1, h=260, left=58, right=18, top=14, bottom=42,
                 xlabel="", ylabel="", xticks=None, yticks=None, xfmt=fmt, yfmt=fmt, w=W, ox=0, oy=0):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.w, self.h, self.l, self.r, self.t, self.b = w, h, left, right, top, bottom
        self.ox, self.oy = ox, oy
        self.parts = []
        yt = yticks if yticks is not None else nice_ticks(y0, y1)
        for v in yt:
            y = self.y(v)
            self.parts.append(f'<line class="grid" x1="{self.ox + left}" x2="{self.ox + w - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
            self.parts.append(f'<text class="tick" x="{self.ox + left - 8}" y="{y + 4:.1f}" text-anchor="end">{esc(yfmt(v))}</text>')
        if xticks is None:
            xticks = nice_ticks(x0, x1, 6)
        for v in xticks:
            lab = xfmt(v) if not isinstance(v, tuple) else v[1]
            v = v if not isinstance(v, tuple) else v[0]
            self.parts.append(f'<text class="tick" x="{self.x(v):.1f}" y="{self.oy + h - bottom + 18}" text-anchor="middle">{esc(lab)}</text>')
        self.parts.append(f'<line class="axis" x1="{self.ox + left}" x2="{self.ox + w - right}" y1="{self.y(y0):.1f}" y2="{self.y(y0):.1f}"/>')
        if xlabel:
            self.parts.append(f'<text class="label" x="{self.ox + (left + w - right) / 2:.1f}" y="{self.oy + h - 6}" text-anchor="middle">{esc(xlabel)}</text>')
        if ylabel:
            cy = self.oy + (top + h - bottom) / 2
            self.parts.append(f'<text class="label" transform="translate({self.ox + 14},{cy:.1f}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')

    def x(self, v):
        return self.ox + self.l + (v - self.x0) / (self.x1 - self.x0) * (self.w - self.l - self.r)

    def y(self, v):
        return self.oy + self.h - self.b - (v - self.y0) / (self.y1 - self.y0) * (self.h - self.t - self.b)

    def line(self, pts, cls, step=False, tip=None):
        d, prev = [], None
        for px, py in pts:
            X, Y = self.x(px), self.y(py)
            if prev is None:
                d.append(f"M{X:.1f},{Y:.1f}")
            elif step:
                d.append(f"H{X:.1f}V{Y:.1f}")
            else:
                d.append(f"L{X:.1f},{Y:.1f}")
            prev = (X, Y)
        self.parts.append(f'<path class="ln {cls}" d="{"".join(d)}"/>')

    def dot(self, px, py, cls, tip="", r=4.5):
        self.parts.append(f'<circle class="dot {cls}" cx="{self.x(px):.1f}" cy="{self.y(py):.1f}" r="{r}" data-tip="{esc(tip)}"/>')

    def bar(self, cx, v, width, cls, tip="", base=None):
        base = self.y0 if base is None else base
        y1, y0 = self.y(v), self.y(base)
        x = self.x(cx) - width / 2
        hgt = max(y0 - y1, 0.5)
        r = min(4, hgt, width / 2)
        d = (f"M{x:.1f},{y0:.1f}V{y1 + r:.1f}Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f}"
             f"H{x + width - r:.1f}Q{x + width:.1f},{y1:.1f} {x + width:.1f},{y1 + r:.1f}V{y0:.1f}Z")
        self.parts.append(f'<path class="bar {cls}" d="{d}" data-tip="{esc(tip)}"/>')

    def hbar(self, y, v0, v1, height, cls, tip="", round_end=True):
        x0, x1 = self.x(v0), self.x(v1)
        Y = self.y(y) - height / 2
        r = min(4, height / 2, max(x1 - x0, 0.5)) if round_end else 0
        d = (f"M{x0:.1f},{Y:.1f}H{x1 - r:.1f}Q{x1:.1f},{Y:.1f} {x1:.1f},{Y + r:.1f}"
             f"V{Y + height - r:.1f}Q{x1:.1f},{Y + height:.1f} {x1 - r:.1f},{Y + height:.1f}H{x0:.1f}Z")
        self.parts.append(f'<path class="bar {cls}" d="{d}" data-tip="{esc(tip)}"/>')

    def rect(self, v0, v1, y, height, cls, tip=""):
        x0, x1 = self.x(v0), self.x(v1)
        self.parts.append(f'<rect class="bar {cls}" x="{x0:.1f}" y="{self.y(y) - height / 2:.1f}" width="{max(x1 - x0, 0.6):.1f}" height="{height}" data-tip="{esc(tip)}"/>')

    def hline(self, v, cls="ref", label=None):
        y = self.y(v)
        self.parts.append(f'<line class="{cls}" x1="{self.ox + self.l}" x2="{self.ox + self.w - self.r}" y1="{y:.1f}" y2="{y:.1f}"/>')
        if label:
            self.parts.append(f'<text class="note" x="{self.ox + self.w - self.r - 4}" y="{y - 5:.1f}" text-anchor="end">{esc(label)}</text>')

    def vline(self, v, cls="ref"):
        x = self.x(v)
        self.parts.append(f'<line class="{cls}" x1="{x:.1f}" x2="{x:.1f}" y1="{self.oy + self.t}" y2="{self.y(self.y0):.1f}"/>')

    def text(self, px, py, s, cls="note", anchor="start", dx=0, dy=0):
        self.parts.append(f'<text class="{cls}" x="{self.x(px) + dx:.1f}" y="{self.y(py) + dy:.1f}" text-anchor="{anchor}">{esc(s)}</text>')

    def category(self, cx, name):
        for j, part in enumerate(name.split("\n")):
            self.parts.append(f'<text class="tick" x="{self.x(cx):.1f}" y="{self.y(self.y0) + 18 + 14 * j:.1f}" text-anchor="middle">{part}</text>')

    def row_label(self, y, name, x, muted=True):
        style = "" if muted else ' style="fill:var(--ink2)"'
        self.parts.append(f'<text class="tick" x="{x}" y="{self.y(y) + 4:.1f}" text-anchor="end"{style}>{name}</text>')

    def whisker(self, cx, lo, hi):
        x = self.x(cx)
        self.parts.append(f'<line class="axis" style="stroke:var(--ink2)" x1="{x:.1f}" x2="{x:.1f}" y1="{self.y(lo):.1f}" y2="{self.y(hi):.1f}"/>')

    def raw(self, s):
        self.parts.append(s)

    def svg(self):
        return "".join(self.parts)


def svg(body, h, w=W, label=""):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
            f'preserveAspectRatio="xMidYMid meet">{body}</svg>')


def legend(items):
    """items: [(css class, label, kind)] kind in bar|line|dot."""
    out = []
    for cls, label, *kind in items:
        k = kind[0] if kind else "bar"
        out.append(f'<span class="key"><i class="sw {k} {cls}"></i>{esc(label)}</span>')
    return f'<div class="legend">{"".join(out)}</div>'


def table(head, rows, num_from=1):
    th = "".join(f'<th class="{"num" if i >= num_from else ""}">{esc(h)}</th>' for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(
        f'<td class="{"num" if i >= num_from else ""}">{c if isinstance(c, Raw) else esc(c)}</td>'
        for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


class Raw(str):
    pass


def figure(n, title, chart, caption, legend_html="", data=None, kind="Figure"):
    det = f'<details><summary>Data</summary>{data}</details>' if data else ""
    return (f'<figure id="{kind.lower()}-{n}"><div class="plate">{legend_html}{chart}</div>'
            f'<figcaption><b>{kind} {n}. {esc(title)}</b> {caption}</figcaption>{det}</figure>')


CSS = """
:root{--page:#f7f8fa;--surface:#fdfdfe;--ink:#0c0e12;--ink2:#474c56;--muted:#7c828d;--grid:#e3e5ea;--axis:#bfc3cb;
--rule:#d5d8de;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--s7:#6250d6;--s8:#e34948;
--neutral:#a3a8b3;--s1soft:#b7d3f6;--accent:#184f95;--crit:#d03b3b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--page:#0e0f11;--surface:#17181b;--ink:#eef0f3;--ink2:#c0c4cc;
--muted:#878c96;--grid:#2a2c31;--axis:#3a3d44;--rule:#2f3238;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;
--s6:#0ca30c;--s7:#9085e9;--s8:#e66767;--neutral:#6b707a;--s1soft:#184f95;--accent:#86b6ef;--crit:#e66767;color-scheme:dark}}
:root[data-theme="dark"]{--page:#0e0f11;--surface:#17181b;--ink:#eef0f3;--ink2:#c0c4cc;--muted:#878c96;--grid:#2a2c31;--axis:#3a3d44;
--rule:#2f3238;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--s7:#9085e9;--s8:#e66767;
--neutral:#6b707a;--s1soft:#184f95;--accent:#86b6ef;--crit:#e66767;color-scheme:dark}
body{background:var(--page);color:var(--ink);font:16px/1.6 "Source Serif 4",Georgia,"Times New Roman",serif;
padding-block:40px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:780px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1,h2,h3,.ui,figure .plate,table,details,.legend{font-family:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif}
h1{font-size:30px;line-height:1.15;font-weight:650;letter-spacing:-.015em;margin:0;text-wrap:balance}
h2{font-size:19px;font-weight:650;margin:18px 0 0;padding-top:20px;border-top:1px solid var(--rule);text-wrap:balance}
h3{font-size:15px;font-weight:650;margin:0}
p{margin:0;max-width:68ch}
.lede{font-size:18px;color:var(--ink2)}
.meta{font:13px/1.5 "Inter",system-ui,sans-serif;color:var(--muted)}
section{display:flex;flex-direction:column;gap:16px}
ul{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;max-width:68ch}
code{font:13px/1.4 ui-monospace,"SF Mono",Menlo,monospace;background:color-mix(in srgb,var(--ink) 7%,transparent);padding:1px 5px;border-radius:4px}
figure{margin:0;display:flex;flex-direction:column;gap:10px}
.plate{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:14px 12px 8px;min-width:0}
.plate svg{display:block;width:100%;height:auto}
figcaption{font-size:14.5px;line-height:1.5;color:var(--ink2);max-width:74ch}
figcaption b{color:var(--ink);font-weight:650}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;color:var(--ink2);padding:0 6px 8px}
.key{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px}
.sw.line{height:3px;width:16px;border-radius:2px}.sw.dot{width:10px;height:10px;border-radius:50%}
.sw.s1{background:var(--s1)}.sw.s2{background:var(--s2)}.sw.s3{background:var(--s3)}.sw.s4{background:var(--s4)}
.sw.s5{background:var(--s5)}.sw.s7{background:var(--s7)}.sw.s8{background:var(--s8)}.sw.neutral{background:var(--neutral)}
.sw.soft{background:var(--s1soft)}.sw.crit{background:var(--crit)}
svg text{font-family:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif}
.tick{font-size:11.5px;fill:var(--muted);font-variant-numeric:tabular-nums}
.label{font-size:12px;fill:var(--ink2)}.note{font-size:11.5px;fill:var(--ink2)}.val{font-size:11.5px;fill:var(--ink);font-variant-numeric:tabular-nums}
.ptitle{font-size:12.5px;fill:var(--ink);font-weight:600}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--muted);stroke-width:1;stroke-dasharray:none;opacity:.9}
.ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ln.s1{stroke:var(--s1)}.ln.s2{stroke:var(--s2)}.ln.s3{stroke:var(--s3)}.ln.s4{stroke:var(--s4)}.ln.s5{stroke:var(--s5)}
.ln.s7{stroke:var(--s7)}.ln.s8{stroke:var(--s8)}.ln.neutral{stroke:var(--neutral)}
.bar.s1,.dot.s1{fill:var(--s1)}.bar.s2,.dot.s2{fill:var(--s2)}.bar.s3,.dot.s3{fill:var(--s3)}.bar.s4,.dot.s4{fill:var(--s4)}
.bar.s5,.dot.s5{fill:var(--s5)}.bar.s7,.dot.s7{fill:var(--s7)}.bar.s8,.dot.s8{fill:var(--s8)}
.bar.neutral,.dot.neutral{fill:var(--neutral)}.bar.soft{fill:var(--s1soft)}.bar.crit,.dot.crit{fill:var(--crit)}
.dot{stroke:var(--surface);stroke-width:2}
.bar,.dot{transition:opacity .12s}.bar:hover,.dot:hover{opacity:.78}
.scroll{overflow-x:auto;min-width:0}
table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--ink2);border-bottom:1px solid var(--axis);white-space:nowrap}
td.num,th.num{text-align:right}
details{font-size:13px;color:var(--ink2)}summary{cursor:pointer;color:var(--accent);width:max-content}
details .scroll{margin-top:8px}
summary:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
a{color:var(--accent)}
.callout{border-left:3px solid var(--accent);padding:2px 0 2px 14px;color:var(--ink2)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);font:12px/1.4 "Inter",system-ui,sans-serif;
padding:6px 9px;border-radius:5px;max-width:260px;z-index:20;white-space:pre-line}
@media (max-width:520px){h1{font-size:24px}body{font-size:15px}}
@media (prefers-reduced-motion:reduce){.bar,.dot{transition:none}}
"""

JS = """
<div id="tip" hidden></div>
<script>
(function(){var t=document.getElementById('tip');
document.addEventListener('pointermove',function(e){var el=e.target.closest&&e.target.closest('[data-tip]');
if(!el||!el.getAttribute('data-tip')){t.hidden=true;return}
t.textContent=el.getAttribute('data-tip');t.hidden=false;
var x=Math.min(e.clientX+14,window.innerWidth-t.offsetWidth-8),y=e.clientY+16;
if(y+t.offsetHeight>window.innerHeight-8)y=e.clientY-t.offsetHeight-10;
t.style.left=Math.max(8,x)+'px';t.style.top=y+'px'});
document.addEventListener('pointerleave',function(){t.hidden=true})})();
</script>
"""


def page(title, body):
    return (f'<title>{esc(title)}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;650&'
            'family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">\n'
            f'<style>{CSS}</style>\n<main>{body}</main>\n{JS}')
