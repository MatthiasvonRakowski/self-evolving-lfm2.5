"""Figures from aggregate_results.py's output (<base-dir>/final_results.json).

    python plot_results.py --base-dir runs

Writes <base-dir>/figures/scores.svg (mean ± std per model and method, one panel per benchmark) and
deltas.svg (paired per-seed differences to the baseline, filled marks = significant after Holm),
summary.svg (the same as bars of the mean difference, without the per-seed marks), plus
.png and .pdf copies when rsvg-convert is installed. Plain SVG, no plotting library: open the .svg in a
browser and hover a mark for its numbers. Rows are grouped by executor architecture, non-Transformer
first, with the architecture under each name. The tables behind the figures are <base-dir>/FINAL_RESULTS.md.
"""
import argparse
import html
import json
import math
import os
import shutil
import statistics
import subprocess
from collections import defaultdict

BENCHMARK_ORDER = ["gsm8k", "ifeval", "mmlu_pro"]
BENCHMARK_NAMES = {"gsm8k": "GSM8K", "ifeval": "IFEval", "mmlu_pro": "MMLU-Pro"}
METRIC_NAMES = {"gsm8k": "accuracy", "ifeval": "prompt-strict accuracy", "mmlu_pro": "accuracy, strict parse"}
# Rows come grouped by architecture, non-Transformer executors first: the groups of src/architectures.py.
MODEL_ORDER = ["lfm2_5_16k", "granite4_1b_h_16k", "falcon_h1_1_5b_16k", "rwkv7_1_5b_16k",
               "qwen3_1_7b_16k", "granite4_1b_16k", "falcon3_1b_16k"]
MODEL_NAMES = {"lfm2_5_16k": "LFM2.5", "qwen3_1_7b_16k": "Qwen3 1.7B", "granite4_1b_16k": "Granite4 1B",
               "granite4_1b_h_16k": "Granite4 1B-H", "falcon_h1_1_5b_16k": "Falcon-H1 1.5B",
               "falcon3_1b_16k": "Falcon3 1B", "rwkv7_1_5b_16k": "RWKV7 1.5B"}
MODEL_ARCH = {"lfm2_5_16k": ("non-transformer", "conv + attention hybrid"),
              "granite4_1b_h_16k": ("non-transformer", "Mamba-2 + attention hybrid"),
              "falcon_h1_1_5b_16k": ("non-transformer", "Mamba-2 + attention hybrid"),
              "rwkv7_1_5b_16k": ("non-transformer", "RWKV-7 recurrent"),
              "qwen3_1_7b_16k": ("transformer", "decoder-only Transformer"),
              "granite4_1b_16k": ("transformer", "decoder-only Transformer"),
              "falcon3_1b_16k": ("transformer", "decoder-only Transformer")}
GROUP_NAMES = {"non-transformer": "non-Transformer", "transformer": "Transformer"}
ARTIFACT_ORDER = ["baseline", "aflow", "textgrad", "mipro", "bilevel"]
# Colour follows the method in every figure; the shape repeats the identity so colour is never the
# only cue. The three hues pass the colour-vision checks of the dataviz palette for all pairs; the
# baseline is a neutral reference, not a fourth hue.
STYLE = {"baseline": ("#666666", "circle", "Baseline (seed workflow)"),
         "aflow": ("#257de0", "circle", "AFlow"),
         "mipro": ("#f47230", "square", "MIPRO"),
         "bilevel": ("#00b894", "diamond", "Bilevel")}
FALLBACK_STYLE = ("#9c9c9c", "triangle", None)

TEXT, TEXT2, GRID, ZERO, SURFACE = "#191919", "#666666", "#e5e5e5", "#9c9c9c", "#ffffff"
FONT = 'font-family="Helvetica, Arial, sans-serif"'
ROW_H, GROUP_GAP, GUTTER, PANEL_W, GAP, TOP, MARGIN = 50, 28, 176, 300, 34, 112, 16


def style(artifact):
    color, shape, label = STYLE.get(artifact, FALLBACK_STYLE)
    return color, shape, label or artifact


def model_name(label):
    return MODEL_NAMES.get(label, label.replace("_16k", ""))


def arch(label):
    return MODEL_ARCH.get(label, ("unknown", ""))


def row_layout(models):
    """Row tops relative to the panel top, with a gap before each new architecture group.
    Returns (tops, spans, height): spans are the (top, bottom) of each group."""
    tops, spans, y, start, prev = [], [], 0, 0, None
    for m in models:
        group = arch(m)[0]
        if prev is not None and group != prev:
            spans.append((start, y))
            y += GROUP_GAP
            start = y
        tops.append(y)
        y += ROW_H
        prev = group
    spans.append((start, y))
    return tops, spans, y


def ordered(values, order):
    values = set(values)
    return [v for v in order if v in values] + sorted(v for v in values if v not in order)


def load(base_dir):
    with open(os.path.join(base_dir, "final_results.json")) as f:
        data = json.load(f)
    return (data.get("eval_rows", []), data.get("paired_comparisons", []),
            data.get("invalid_rows", []), data.get("seeds", []))


def summarise(eval_rows):
    """(benchmark, model, artifact) -> (mean, std, n) over seeds; benchmark -> (transfer, trained_on)."""
    cells, meta = defaultdict(list), {}
    for r in eval_rows:
        cells[(r["benchmark"], r["model"], r["artifact"])].append(float(r["score"]))
        meta[r["benchmark"]] = (bool(r.get("transfer")), r.get("trained_on"))
    stats = {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0, len(v)) for k, v in cells.items()}
    return stats, meta


def paired_to_baseline(comparisons):
    """(benchmark, model, method) -> [(seed, diff, p_holm)] for the comparisons against the baseline."""
    diffs = defaultdict(list)
    for c in comparisons:
        if c.get("reference") == "baseline" and c.get("diff") is not None:
            diffs[(c["benchmark"], c["model"], c["method"])].append((c["seed"], float(c["diff"]), c.get("p_holm")))
    return diffs


def axis(lo, hi):
    span = max(hi - lo, 0.05)
    lo, hi = lo - span * 0.08, hi + span * 0.08
    step = 0.2 if span > 0.9 else 0.1 if span > 0.35 else 0.05
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    ticks, t = [], lo
    while t <= hi + 1e-9:
        ticks.append(round(t, 4))
        t += step
    return lo, hi, ticks


def lanes(n):
    return [(i - (n - 1) / 2) * 12 for i in range(n)]


def fmt_tick(t):
    return ("%.2f" % t).rstrip("0").rstrip(".") if t else "0"


# -- SVG primitives ----------------------------------------------------------------------------------

def text(x, y, s, color=TEXT, size=12, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {FONT}>{html.escape(str(s))}</text>')


def line(x1, y1, x2, y2, color, width=1, opacity=1.0):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" stroke-opacity="{opacity}" stroke-linecap="round"/>')


def mark(shape, cx, cy, r, color, hollow=False, title=None):
    """A >= 8 px mark with a 2 px surface ring (filled) or a 2 px coloured outline (hollow)."""
    face, edge = (SURFACE, color) if hollow else (color, SURFACE)
    attrs = f'fill="{face}" stroke="{edge}" stroke-width="2"'
    if shape == "circle":
        body = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" {attrs}/>'
    elif shape == "square":
        body = f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" {attrs}/>'
    elif shape == "diamond":
        k = r * 1.3
        body = f'<polygon points="{cx:.1f},{cy - k:.1f} {cx + k:.1f},{cy:.1f} {cx:.1f},{cy + k:.1f} {cx - k:.1f},{cy:.1f}" {attrs}/>'
    else:
        k = r * 1.25
        body = f'<polygon points="{cx:.1f},{cy - k:.1f} {cx + k:.1f},{cy + k * 0.8:.1f} {cx - k:.1f},{cy + k * 0.8:.1f}" {attrs}/>'
    if title:
        return f"<g>{body}<title>{html.escape(title)}</title></g>"
    return body


def bar(x_zero, x_end, cy, color, thickness=8, title=None):
    """A thin rounded bar from the zero line to the value, 2 px of surface kept free around it."""
    x1, x2 = (x_zero, x_end) if x_end >= x_zero else (x_end, x_zero)
    body = (f'<rect x="{x1:.1f}" y="{cy - thickness / 2:.1f}" width="{max(x2 - x1, 1):.1f}" height="{thickness}" '
            f'rx="{thickness / 2}" fill="{color}"/>')
    if title:
        return f"<g>{body}<title>{html.escape(title)}</title></g>"
    return body


def legend(x, y, entries):
    """entries: [(artifact, label, hollow)] drawn in one row; returns (svg, x after the row)."""
    out = []
    for artifact, label, hollow in entries:
        color, shape, _ = style(artifact)
        out.append(mark(shape, x + 6, y, 5, color, hollow=hollow))
        out.append(text(x + 18, y + 4, label, TEXT))
        x += 18 + 7 * len(label) + 22
    return "\n".join(out), x


def panel_frame(x0, y0, w, models, lo, hi, ticks, title, subtitle, xlabel):
    tops, spans, rows_h = row_layout(models)
    bottom = y0 + rows_h
    sx = lambda v: x0 + (v - lo) / (hi - lo) * w
    out = [text(x0, y0 - 26, title, TEXT, 13, weight="bold"), text(x0, y0 - 11, subtitle, TEXT2, 11)]
    for t in ticks:
        out += [line(sx(t), y0 + a, sx(t), y0 + b, GRID, 1) for a, b in spans]
        out.append(text(sx(t), bottom + 17, fmt_tick(t), TEXT2, 11, "middle"))
    for y in sorted({y0 + top for top in tops} | {y0 + b for _, b in spans}):
        out.append(line(x0, y, x0 + w, y, GRID, 1))
    out.append(text(x0 + w / 2, bottom + 34, xlabel, TEXT2, 11, "middle"))
    return out, sx


def model_labels(y0, models):
    """Model name with its architecture underneath; a bold group header above each architecture group."""
    tops, _, _ = row_layout(models)
    out, prev = [], None
    for m, top in zip(models, tops):
        group, detail = arch(m)
        if group != prev and group in GROUP_NAMES:
            out.append(text(GUTTER - 10, y0 + top - 9, GROUP_NAMES[group], TEXT, 11, "end", weight="bold"))
        prev = group
        cy = y0 + top + ROW_H / 2
        out.append(text(GUTTER - 10, cy + (1 if detail else 4), model_name(m), TEXT, 12, "end"))
        if detail:
            out.append(text(GUTTER - 10, cy + 14, detail, TEXT2, 10, "end"))
    return out


def document(width, height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">\n<rect width="{width}" height="{height}" fill="{SURFACE}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def footnote(invalid_rows, seeds):
    note = f"Seeds: {', '.join(str(s) for s in seeds)}. Table: FINAL_RESULTS.md." if seeds else "Table: FINAL_RESULTS.md."
    if invalid_rows:
        cells = "; ".join(f"seed {r['seed']} {BENCHMARK_NAMES.get(r['benchmark'], r['benchmark'])} "
                          f"{model_name(r['model'])} {style(r['artifact'])[2]}" for r in invalid_rows)
        note += f" Excluded (execution-error rate above the threshold): {cells}."
    return note


# -- figures -------------------------------------------------------------------------------------------

def scores_figure(stats, meta, invalid_rows, seeds):
    benchmarks = ordered({k[0] for k in stats}, BENCHMARK_ORDER)
    models = ordered({k[1] for k in stats}, MODEL_ORDER)
    artifacts = ordered({k[2] for k in stats}, ARTIFACT_ORDER)
    width = GUTTER + len(benchmarks) * PANEL_W + (len(benchmarks) - 1) * GAP + MARGIN
    tops, spans, rows_h = row_layout(models)
    height = TOP + rows_h + 86
    body = [text(MARGIN, 26, "Accuracy by executor and optimiser, mean ± 1 std over seeds", TEXT, 15, weight="bold")]
    body.append(legend(MARGIN, 50, [(a, style(a)[2], False) for a in artifacts])[0])
    body += model_labels(TOP, models)
    offsets = lanes(len(artifacts))
    for j, bench in enumerate(benchmarks):
        x0 = GUTTER + j * (PANEL_W + GAP)
        vals = [stats[(bench, m, a)] for m in models for a in artifacts if (bench, m, a) in stats]
        lo, hi, ticks = axis(min(v[0] - v[1] for v in vals), max(v[0] + v[1] for v in vals))
        transfer, trained_on = meta.get(bench, (False, None))
        subtitle = f"transfer from {BENCHMARK_NAMES.get(trained_on, trained_on)} artifacts" if transfer else "training benchmark"
        frame, sx = panel_frame(x0, TOP, PANEL_W, models, lo, hi, ticks, BENCHMARK_NAMES.get(bench, bench),
                                subtitle, METRIC_NAMES.get(bench, "score"))
        body += frame
        for i, m in enumerate(models):
            cy = TOP + tops[i] + ROW_H / 2
            for a, off in zip(artifacts, offsets):
                if (bench, m, a) not in stats:
                    continue
                mean, std, n = stats[(bench, m, a)]
                color, shape, label = style(a)
                body.append(line(sx(mean - std), cy + off, sx(mean + std), cy + off, color, 2, 0.5))
                body.append(mark(shape, sx(mean), cy + off, 5, color,
                                 title=f"{model_name(m)} · {label}: {mean:.3f} ± {std:.3f} (n={n})"))
    body.append(text(MARGIN, height - 12, footnote(invalid_rows, seeds), TEXT2, 11))
    return document(width, height, body)


def deltas_figure(diffs, meta, invalid_rows, seeds):
    benchmarks = ordered({k[0] for k in diffs}, BENCHMARK_ORDER)
    models = ordered({k[1] for k in diffs}, MODEL_ORDER)
    methods = ordered({k[2] for k in diffs}, ARTIFACT_ORDER)
    width = GUTTER + len(benchmarks) * PANEL_W + (len(benchmarks) - 1) * GAP + MARGIN
    tops, spans, rows_h = row_layout(models)
    height = TOP + rows_h + 86
    body = [text(MARGIN, 26, "Difference to the baseline on the same test questions, per seed", TEXT, 15, weight="bold")]
    row, x = legend(MARGIN, 50, [(mth, style(mth)[2], False) for mth in methods])
    body.append(row)
    body.append(text(x, 54, "small mark = one seed, filled when p < 0.05 (McNemar, Holm within seed × model); "
                        "large mark = mean over seeds", TEXT2, 11))
    body += model_labels(TOP, models)
    offsets = lanes(len(methods))
    for j, bench in enumerate(benchmarks):
        x0 = GUTTER + j * (PANEL_W + GAP)
        vals = [d for key, lst in diffs.items() if key[0] == bench for _, d, _ in lst] + [0.0]
        lo, hi, ticks = axis(min(vals), max(vals))
        transfer, trained_on = meta.get(bench, (False, None))
        subtitle = f"transfer from {BENCHMARK_NAMES.get(trained_on, trained_on)} artifacts" if transfer else "training benchmark"
        frame, sx = panel_frame(x0, TOP, PANEL_W, models, lo, hi, ticks, BENCHMARK_NAMES.get(bench, bench),
                                subtitle, "method minus baseline, " + METRIC_NAMES.get(bench, "score"))
        body += frame
        body += [line(sx(0), TOP + a, sx(0), TOP + b, ZERO, 1.5) for a, b in spans]
        for i, m in enumerate(models):
            cy = TOP + tops[i] + ROW_H / 2
            for mth, off in zip(methods, offsets):
                points = diffs.get((bench, m, mth))
                if not points:
                    continue
                color, shape, label = style(mth)
                for seed, d, p in sorted(points):
                    significant = p is not None and p < 0.05
                    body.append(mark(shape, sx(d), cy + off, 4, color, hollow=not significant,
                                     title=f"{model_name(m)} · {label} · seed {seed}: {d:+.3f}"
                                           + (f" (p Holm {p:.3f})" if p is not None else "")))
                mean = statistics.mean(d for _, d, _ in points)
                body.append(mark(shape, sx(mean), cy + off, 6, color,
                                 title=f"{model_name(m)} · {label}: mean {mean:+.3f} over {len(points)} seeds"))
    body.append(text(MARGIN, height - 12, footnote(invalid_rows, seeds), TEXT2, 11))
    return document(width, height, body)


def summary_figure(diffs, meta, invalid_rows, seeds):
    """The deltas figure without the per-seed marks: one bar per method and model, mean difference to
    the baseline over seeds, with a whisker for ± 1 std over seeds."""
    benchmarks = ordered({k[0] for k in diffs}, BENCHMARK_ORDER)
    models = ordered({k[1] for k in diffs}, MODEL_ORDER)
    methods = ordered({k[2] for k in diffs}, ARTIFACT_ORDER)
    width = GUTTER + len(benchmarks) * PANEL_W + (len(benchmarks) - 1) * GAP + MARGIN
    tops, spans, rows_h = row_layout(models)
    height = TOP + rows_h + 86
    body = [text(MARGIN, 26, "Gain or loss against the baseline, mean over seeds", TEXT, 15, weight="bold")]
    row, x = legend(MARGIN, 50, [(mth, style(mth)[2], False) for mth in methods])
    body.append(row)
    body.append(text(x, 54, "bar = mean difference to the baseline over seeds; whisker = ± 1 std over seeds; "
                        "right of the line = better than the baseline", TEXT2, 11))
    body += model_labels(TOP, models)
    offsets = lanes(len(methods))
    for j, bench in enumerate(benchmarks):
        x0 = GUTTER + j * (PANEL_W + GAP)
        means = {key: statistics.mean(d for _, d, _ in pts) for key, pts in diffs.items() if key[0] == bench}
        stds = {key: (statistics.stdev([d for _, d, _ in diffs[key]]) if len(diffs[key]) > 1 else 0.0) for key in means}
        lo, hi, ticks = axis(min([means[k] - stds[k] for k in means] + [0.0]), max([means[k] + stds[k] for k in means] + [0.0]))
        transfer, trained_on = meta.get(bench, (False, None))
        subtitle = f"transfer from {BENCHMARK_NAMES.get(trained_on, trained_on)} artifacts" if transfer else "training benchmark"
        frame, sx = panel_frame(x0, TOP, PANEL_W, models, lo, hi, ticks, BENCHMARK_NAMES.get(bench, bench),
                                subtitle, "method minus baseline, " + METRIC_NAMES.get(bench, "score"))
        body += frame
        for i, m in enumerate(models):
            cy = TOP + tops[i] + ROW_H / 2
            for mth, off in zip(methods, offsets):
                key = (bench, m, mth)
                if key not in means:
                    continue
                color, _, label = style(mth)
                n = len(diffs[key])
                body.append(bar(sx(0), sx(means[key]), cy + off, color, 8,
                                title=f"{model_name(m)} · {label}: {means[key]:+.3f} ± {stds[key]:.3f} (n={n})"))
                body.append(line(sx(means[key] - stds[key]), cy + off, sx(means[key] + stds[key]), cy + off, TEXT, 1.5, 0.6))
        body += [line(sx(0), TOP + a, sx(0), TOP + b, TEXT, 1.5) for a, b in spans]
    body.append(text(MARGIN, height - 12, footnote(invalid_rows, seeds), TEXT2, 11))
    return document(width, height, body)


def convert(svg_path):
    """PNG (2x) and PDF next to the SVG when rsvg-convert is installed; returns the files written."""
    tool = shutil.which("rsvg-convert")
    if not tool:
        return []
    written = []
    for fmt, extra in (("png", ["--zoom", "2"]), ("pdf", [])):
        out = os.path.splitext(svg_path)[0] + "." + fmt
        subprocess.run([tool, "-f", fmt, *extra, svg_path, "-o", out], check=True)
        written.append(out)
    return written


def build_figures(base_dir, out_dir=None):
    eval_rows, comparisons, invalid_rows, seeds = load(base_dir)
    if not eval_rows:
        raise SystemExit(f"no evaluation rows in {os.path.join(base_dir, 'final_results.json')}")
    out_dir = out_dir or os.path.join(base_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    stats, meta = summarise(eval_rows)
    figures = {"scores.svg": scores_figure(stats, meta, invalid_rows, seeds)}
    diffs = paired_to_baseline(comparisons)
    if diffs:
        figures["deltas.svg"] = deltas_figure(diffs, meta, invalid_rows, seeds)
        figures["summary.svg"] = summary_figure(diffs, meta, invalid_rows, seeds)
    written = []
    for name, svg in figures.items():
        path = os.path.join(out_dir, name)
        with open(path, "w") as f:
            f.write(svg)
        written.append(path)
        written += convert(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-dir", default="runs", dest="base_dir")
    parser.add_argument("--out", default=None, help="Output folder (default <base-dir>/figures).")
    args = parser.parse_args()
    for path in build_figures(args.base_dir, args.out):
        print("Written:", path)


if __name__ == "__main__":
    main()
