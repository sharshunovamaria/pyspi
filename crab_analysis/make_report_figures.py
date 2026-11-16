"""
make_report_figures.py  -  draws the report figures from YOUR OWN output files.
Nothing is typed in by hand: every number is read from a log, a table or a chain.

Each figure is drawn only if you give its input.  Examples (run in the project folder):

 1) Revolution 1019 (or any revolution): Crab alone vs Crab fitted together with the pulsar
      python make_report_figures.py \
          --batches-one  rev1019_b4.log   --label-one "Crab only (1 source)" \
          --batches-two  rev1019_two.log  --label-two "Crab, fitted together with pulsar" \
          --title "Revolution 1019"
    (the logs are the screen output of run_analysis.py with batch_size 4, saved with
     `python run_analysis.py CONFIG 2>&1 | tee NAME.log`)

 2) Bin-width tests (the two sweep scripts print a "=== Summary: DERIVED quantities ..." table;
    save the screen output of the sweep, or paste that table into a text file):
      python make_report_figures.py --sweep-nchannels sweep_nchannels.txt
      python make_report_figures.py --sweep-binning   sweep_binning.txt

 3) All revolutions (the cache written by fit_per_revolution.py, or its printed summary table):
      python make_report_figures.py --per-revolution per_revolution_results.json
      python make_report_figures.py --per-revolution per_revolution_results.json \
          --per-revolution-two per_revolution_results_two.json

 4) Posterior histograms of the derived quantities, one curve per run, for example one per
    bin setting (a Band chain, MultiNest's 1-post_equal_weights.dat; the first 4 columns
    must be K, alpha, xp, beta of the Crab):
      python make_report_figures.py \
          --posterior "10 channels=PATH/1-post_equal_weights.dat" \
          --posterior "60 channels=PATH2/1-post_equal_weights.dat"

Options valid for all: --outdir figures  (default)   --dpi 200
Needs only numpy and matplotlib.
"""
import argparse, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- style: validated categorical slots 1-6 (blue, orange, aqua, yellow, magenta, green) ----
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUE, ORANGE, GREY, INK, MUTE = COLORS[0], COLORS[1], "#6b6b6b", "#222222", "#6b6b6b"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.7, "axes.axisbelow": True, "figure.facecolor": "white"})

NUM = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"
CELL = re.compile(rf"({NUM})\s*\(\s*-({NUM})\s*/\s*\+({NUM})\s*\)")

K_N100 = "N(100keV) [ph/cm2/s/keV]"
K_N40 = "N(40keV)"
K_IDX100 = "photon index @100keV"
K_IDX40 = "photon index @40keV"
K_EF = "energy flux 30-500keV [erg/cm2/s]"


def need_file(path, what):
    if not os.path.isfile(path):
        sys.exit(f"ERROR: file '{path}' does not exist ({what}).\n"
                 f"  Save the screen output of that run into a text file of this name "
                 f"(or paste the table into it), then run again.\n  Files here: "
                 f"{', '.join(sorted(f for f in os.listdir('.') if f.endswith(('.txt', '.log', '.json')))[:15])}")
    return path


def err(lo, hi):
    return np.array([lo, hi])


# ------------------------------------------------------------------ parsers
def parse_sweep_table(path, key):
    """Reads the summary table of a sweep script ('=== Summary: DERIVED quantities ... ===').
    key: text that must occur in the title line ('n_channels' or 'rebinning'). If the title line
    is missing (for example when only the header and rows were pasted), the last header line
    that contains 'N(100keV)' and ' | ' is used.
    Returns rows = [(label, {column name: (median, lo, hi)}), ...]."""
    need_file(path, "sweep summary table")
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    starts = [i + 1 for i, l in enumerate(lines) if "Summary: DERIVED" in l and key in l]
    if not starts:
        starts = [i for i, l in enumerate(lines) if "N(100keV)" in l and " | " in l]
    if not starts:
        sys.exit(f"ERROR: no summary table found in {path}: need a header line with 'N(100keV)' "
                 f"and ' | ' separators (optionally preceded by the '=== Summary: DERIVED ...' line).")
    i = starts[-1]
    header = [p.strip() for p in lines[i].split("|")]
    rows = []
    for line in lines[i + 1:]:
        if " | " not in line:
            if rows:
                break
            continue
        if "FAILED" in line:
            continue
        parts = line.split("|")
        cells = {}
        for j in range(1, min(len(parts), len(header))):
            m = CELL.search(parts[j])
            if m:
                cells[header[j]] = tuple(float(m.group(k)) for k in (1, 2, 3))
        if cells:
            rows.append((parts[0].strip(), cells))
    return rows


def table_columns(rows, keys, path):
    """Keeps only rows that have all wanted columns; says which rows were dropped."""
    good = [(l, c) for l, c in rows if all(k in c for k in keys)]
    for l, c in rows:
        if not all(k in c for k in keys):
            print(f"  WARNING: row '{l}' in {path} is incomplete (missing "
                  f"{[k for k in keys if k not in c]}) and is left out.")
    if not good:
        sys.exit(f"ERROR: no complete row with columns {keys} in {path}")
    return [l for l, _ in good], {k: [c[k] for _, c in good] for k in keys}


def parse_sweep_log(path):
    """Raw screen output of sweep_binning.py (works even if the run never reached the summary table).
    Returns {variant label: {batch index: {quantity: (median, lo, hi)}}}."""
    need_file(path, "screen output of sweep_binning.py")
    out, var, bat = {}, None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^--- size-?\d+ batch \(clusters: (\d+)\) -> .*?_size\d+_batch(\d+) ---", line)
        if m and var is not None:
            bat = int(m.group(2))
            out[var].setdefault(bat, {})
            continue
        m = re.match(r"^--- (\S+) ---\s*$", line)
        if m and not m.group(1).startswith("size"):
            var, bat = m.group(1), None
            out.setdefault(var, {})
            continue
        m = re.match(rf"\s*DERIVED (.+?):\s*({NUM}) -({NUM}) \+({NUM})\s*$", line)
        if m and var is not None and bat is not None:
            out[var][bat][m.group(1)] = tuple(float(m.group(k)) for k in (2, 3, 4))
    return {v: b for v, b in out.items() if b}


def parse_batches(path):
    """Reads the 'Derived quantities per batch' block at the end of a run_analysis.py log.
    Works for one source and for several sources.
    Returns {batch index: {'n': clusters, 'sources': [names in order], name: {quantity: (med, lo, hi)}}}"""
    need_file(path, "log of a run_analysis.py run")
    txt = open(path, encoding="utf-8", errors="replace").read()
    i = txt.rfind("Derived quantities per batch")
    if i < 0:
        sys.exit(f"ERROR: no 'Derived quantities per batch' block in {path}. Is it the screen "
                 f"output of a COMPLETED run_analysis.py run with batch_size set?")
    out, cur, src = {}, None, None
    for line in txt[i:].splitlines():
        m = re.match(r"\s*size\d+_batch(\d+) \((\d+) clusters?\):", line)
        if m:
            cur = int(m.group(1))
            out[cur] = {"n": int(m.group(2)), "sources": []}
            src = "source"
            continue
        m = re.match(r"\s*\[(.+)\]\s*$", line)
        if m and cur is not None:
            src = m.group(1)
            continue
        m = re.match(rf"\s*(.+?):\s*({NUM}) -({NUM}) \+({NUM})\s*$", line)
        if m and cur is not None:
            if src not in out[cur]["sources"]:
                out[cur]["sources"].append(src)
            out[cur].setdefault(src, {})[m.group(1)] = tuple(float(m.group(k)) for k in (2, 3, 4))
    if not out:
        sys.exit(f"ERROR: could not read any batch from {path}")
    return out


def parse_per_revolution(path):
    """per_revolution_results.json (fit_per_revolution.py) or its printed summary table.
    Returns {revolution: {quantity: (med, lo, hi), '_other': {...}}} for the successful ones."""
    need_file(path, "per-revolution results")
    if path.lower().endswith(".json"):
        res = json.load(open(path))
        return {rev: {**{k: tuple(v) for k, v in r["derived"].items()},
                      "_other": {s: {k: tuple(v) for k, v in d.items()}
                                 for s, d in r.get("other_sources", {}).items()}}
                for rev, r in sorted(res.items()) if r.get("ok")}
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    k = [i for i, l in enumerate(lines) if "Summary per revolution" in l]
    if not k:
        sys.exit(f"ERROR: neither JSON nor a 'Summary per revolution' table: {path}")
    header = [p.strip() for p in lines[k[-1] + 1].split("|")]
    out = {}
    for line in lines[k[-1] + 2:]:
        if " | " not in line:
            if out:
                break
            continue
        parts = line.split("|")
        rev = parts[0].split()[0]
        d = {}
        for j in range(1, min(len(parts), len(header))):
            m = CELL.search(parts[j])
            if m:
                d[header[j]] = tuple(float(m.group(q)) for q in (1, 2, 3))
        if d:
            d["_other"] = {}
            out[rev] = d
    return out


def band_density(E, K, a, xp, b, piv=100.0):
    E = np.asarray(E, float)[None, :]
    K, a, xp, b = (np.asarray(v, float)[:, None] for v in (K, a, xp, b))
    Ec = (a - b) * xp / (2 + a)
    low = K * (E / piv) ** a * np.exp(-(2 + a) * E / xp)
    high = K * ((a - b) * xp / ((2 + a) * piv)) ** (a - b) * np.exp(b - a) * (E / piv) ** b
    return np.where(E < Ec, low, high)


def chain_quantities(path):
    """Band chain -> samples of N(100 keV), photon index at 100 keV and energy flux 30-500 keV."""
    d = np.loadtxt(path)
    K, a, xp, b = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    h = 0.01
    Eg = np.geomspace(30, 500, 400)
    n = band_density(np.concatenate([[100.0, 100 * (1 - h), 100 * (1 + h)], Eg]), K, a, xp, b)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    idx = np.log(n[:, 2] / n[:, 1]) / np.log((1 + h) / (1 - h))
    ef = trapz(n[:, 3:] * Eg[None, :] ** 2, np.log(Eg), axis=1) * 1.602176634e-9
    return {K_N100: n[:, 0], K_IDX100: idx, K_EF: ef}


# ------------------------------------------------------------------ plotting helpers
def three_panel(figsize=(12.5, 4.1)):
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    return fig, ax


def style_axis(a, xlabel, ylabel, title):
    a.set_xlabel(xlabel)
    a.set_ylabel(ylabel)
    a.set_title(title, loc="left", fontsize=10.5, color=INK)


def pad_limits(a, y, e, mult=3.0, floor_frac=0.0):
    pad = max(np.max(e) * mult, floor_frac * abs(np.mean(y)))
    a.set_ylim(np.min(y) - pad, np.max(y) + pad)


def finish(fig, outdir, name, title, note, dpi, bottom=0.03):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, color=MUTE)
    fig.tight_layout(rect=(0, bottom, 1, 0.94))
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------------ figures
def fig_nchannels(path, outdir, dpi):
    rows = parse_sweep_table(path, "n_channels")
    labels, cols = table_columns(rows, [K_N100, K_IDX100, K_EF], path)
    x = np.array([float(re.sub(r"\D", "", l)) for l in labels])
    fig, ax = three_panel(figsize=(12.5, 3.8))
    for a, k, scale, unit, t in [
            (ax[0], K_N100, 1e4, "flux density at 100 keV  [1e-4 ph/cm²/s/keV]", "Flux"),
            (ax[1], K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
            (ax[2], K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]:
        if k not in cols:
            sys.exit(f"ERROR: column '{k}' not in the table of {path}; found {list(cols)}")
        v = np.array(cols[k])
        y, e = v[:, 0] * scale, err(v[:, 1] * scale, v[:, 2] * scale)
        a.errorbar(x, y, e, fmt="o", color=BLUE, ms=6, capsize=2.5, lw=1.4)
        a.axhline(np.median(y), color="#bbbbbb", lw=1, ls=":")
        style_axis(a, "number of channels of the model grid", unit, t)
        a.set_xticks(x)
        pad_limits(a, y, e)
        spread = 100 * (y.max() - y.min()) / abs(np.median(y))
        print(f"  n_channels sweep, {k}: spread of the medians {spread:.2f}% (largest error "
              f"{100 * e.max() / abs(np.median(y)):.1f}%)")
    finish(fig, outdir, "fig_n_channels.png",
           "Does the result depend on the model grid (number of channels)?",
           "Dotted line: median. Error bars: 68% interval of the posterior. Read: do the points agree within their bars?",
           dpi)


def fig_binning_log(path, outdir, dpi):
    res = parse_sweep_log(path)
    keys = [K_N100, K_IDX100, K_EF]

    def keyf(v):
        m = re.search(r"(\d+)bins", v)
        return (0, int(m.group(1))) if m else (1, 0)

    variants = [v for v in sorted(res, key=keyf)
                if any(all(k in b for k in keys) for b in res[v].values())]
    if not variants:
        sys.exit(f"ERROR: no completed variant with all of {keys} in {path}")
    batches = sorted({b for v in variants for b in res[v]})
    xs = np.arange(len(variants))
    tick = []
    for v in variants:
        m = re.search(r"(\d+)bins", v)
        tick.append(m.group(1) if m else "no rebin\n(20–500 keV)" if "baseline" in v else v)
    markers = ["o", "s", "D", "^", "v", "P"]
    fig, ax = three_panel(figsize=(12.5, 4.1))
    for a, (k, scale, unit, t) in zip(ax, [
            (K_N100, 1e4, "flux density at 100 keV  [1e-4 ph/cm²/s/keV]", "Flux"),
            (K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
            (K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]):
        for j, b in enumerate(batches):
            pts = [(i, res[v][b][k]) for i, v in enumerate(variants) if b in res[v] and k in res[v][b]]
            if not pts:
                continue
            xi = np.array([p[0] for p in pts]) + (j - (len(batches) - 1) / 2) * 0.08
            val = np.array([p[1] for p in pts])
            y, e = val[:, 0] * scale, err(val[:, 1] * scale, val[:, 2] * scale)
            a.errorbar(xi, y, e, fmt=markers[j % 6] + "-", color=COLORS[j % 6], ms=5.5, capsize=2,
                       lw=0.9, elinewidth=1.3, alpha=0.95, label=f"cluster group {b}")
            spread = 100 * (y.max() - y.min()) / abs(np.mean(y))
            err_pct = 100 * np.mean(e.mean(axis=0)) / abs(np.mean(y))
            print(f"  group {b} | {k}: spread across bin settings {spread:.2f}% "
                  f"(typical statistical error {err_pct:.1f}%)")
        style_axis(a, "number of data bins in 30–500 keV", unit, t)
        a.set_xticks(xs)
        a.set_xticklabels(tick, fontsize=8.5)
    ax[0].legend(frameon=False, fontsize=8.5, loc="best")
    n_cl = ""
    finish(fig, outdir, "fig_binning.png",
           "Does the result depend on the width of the energy bins?",
           "Each colour is the same group of clusters fitted with different binning (fewer bins = wider bins). "
           "Error bars: 68% interval of the posterior. Flat lines = no dependence on bin width.",
           dpi)


def fig_binning(path, outdir, dpi):
    rows = parse_sweep_table(path, "rebinning")
    labels, cols = table_columns(rows, [K_N100, K_IDX100, K_EF], path)
    pos, lab = [], []
    for l in labels:
        m = re.search(r"(\d+)bins", l)
        lab.append(f"{m.group(1)}" if m else "no rebin\n(20–500 keV)" if "baseline" in l else l)
    order = list(range(len(labels)))
    # sort by number of bins, baseline last
    def keyf(i):
        m = re.search(r"(\d+)bins", labels[i])
        return (0, int(m.group(1))) if m else (1, 0)
    order.sort(key=keyf)
    xs = np.arange(len(order))
    fig, ax = three_panel(figsize=(12.5, 3.9))
    for a, k, scale, unit, t in [
            (ax[0], K_N100, 1e4, "flux density at 100 keV  [1e-4 ph/cm²/s/keV]", "Flux"),
            (ax[1], K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
            (ax[2], K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]:
        if k not in cols:
            sys.exit(f"ERROR: column '{k}' not in the table of {path}; found {list(cols)}")
        v = np.array(cols[k])[order]
        y, e = v[:, 0] * scale, err(v[:, 1] * scale, v[:, 2] * scale)
        a.errorbar(xs, y, e, fmt="o", color=BLUE, ms=6, capsize=2.5, lw=1.4)
        a.axhline(np.median(y), color="#bbbbbb", lw=1, ls=":")
        style_axis(a, "number of data bins in 30–500 keV", unit, t)
        a.set_xticks(xs)
        a.set_xticklabels([lab[i] for i in order], fontsize=8.5)
        pad_limits(a, y, e)
        print(f"  binning sweep, {k}: spread of the medians "
              f"{100 * (y.max() - y.min()) / abs(np.median(y)):.2f}%")
    finish(fig, outdir, "fig_binning.png",
           "Does the result depend on the energy-bin width?",
           "Dotted line: median. Error bars: 68% interval of the posterior. Fewer bins = wider bins.",
           dpi)


def fig_batches(path_one, path_two, label_one, label_two, title, outdir, dpi):
    one, two = parse_batches(path_one), parse_batches(path_two)
    ks = sorted(set(one) & set(two))
    if not ks:
        sys.exit("ERROR: the two logs have no batch in common")
    for k in ks:
        if one[k]["n"] != two[k]["n"]:
            print(f"  WARNING: batch {k} has {one[k]['n']} clusters in the first log but "
                  f"{two[k]['n']} in the second: the batches differ, comparison is not like-for-like.")
    srcs2 = two[ks[0]]["sources"]
    target1, target2 = one[ks[0]]["sources"][0], srcs2[0]
    others = srcs2[1:]
    x = np.arange(len(ks))

    def series(d, src, key, scale):
        v = np.array([d[k][src][key] for k in ks])
        return v[:, 0] * scale, err(v[:, 1] * scale, v[:, 2] * scale)

    fig, ax = three_panel()
    panels = [(K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
              (K_N40, 1e3, "flux density at 40 keV  [1e-3 ph/cm²/s/keV]", "Low-energy flux"),
              (K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]
    for a, (key, scale, unit, t) in zip(ax, panels):
        y1, e1 = series(one, target1, key, scale)
        y2, e2 = series(two, target2, key, scale)
        a.errorbar(x - .08, y1, e1, fmt="s", color=ORANGE, ms=6, capsize=2.5, lw=1.4, label=label_one)
        a.errorbar(x + .08, y2, e2, fmt="o", color=BLUE, ms=6, capsize=2.5, lw=1.4, label=label_two)
        allv = [y1, y2]
        if key == K_EF:
            for j, o in enumerate(others):
                try:
                    yo, eo = series(two, o, key, scale)
                except KeyError:
                    continue
                a.errorbar(x, yo, eo, fmt="D", color=COLORS[2 + j], ms=5, capsize=2.5, lw=1.2,
                           label=f"{o} (fitted together)")
                allv.append(yo)
        style_axis(a, "batch of clusters, in time order  (clusters in batch)", unit, t)
        a.set_xticks(x)
        a.set_xticklabels([f"{k}\n({one[k]['n']})" for k in ks], fontsize=8.5)
        lo = min(np.min(v) for v in allv)
        hi = max(np.max(v) for v in allv)
        padv = 0.08 * (hi - lo) + max(np.max(e1), np.max(e2))
        a.set_ylim(min(lo - padv, 0) if key != K_IDX100 else lo - padv, hi + padv)
    h, l = ax[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.045))
    for k in ks:
        pass
    sd1 = np.std([one[k][target1][K_IDX100][0] for k in ks], ddof=1)
    sd2 = np.std([two[k][target2][K_IDX100][0] for k in ks], ddof=1)
    print(f"  scatter of the photon index between batches: {sd1:.3f} ({label_one}) vs {sd2:.3f} ({label_two})")
    finish(fig, outdir, "fig_batches_one_vs_two_sources.png",
           f"{title}: does fitting a second source change the Crab spectrum?",
           "Error bars: 68% intervals of the posterior. Batches with few clusters have larger errors.",
           dpi, bottom=0.10)


def weighted_stats(v, e):
    w = 1 / e ** 2
    mean = np.sum(w * v) / np.sum(w)
    return mean, np.std(v, ddof=1), np.sum(((v - mean) / e) ** 2) / (len(v) - 1)


def fig_per_revolution(path1, path2, label1, label2, outdir, dpi):
    sets = [(parse_per_revolution(path1), label1, ORANGE, "s")]
    if path2:
        sets.append((parse_per_revolution(path2), label2, BLUE, "o"))
    revs = sorted(set().union(*[set(s[0]) for s in sets]))
    x = np.arange(len(revs))
    fig, ax = three_panel(figsize=(13, 4.1))
    for a, (key, scale, unit, t) in zip(ax, [
            (K_N100, 1e4, "flux density at 100 keV  [1e-4 ph/cm²/s/keV]", "Flux"),
            (K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
            (K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]):
        allv, alle = [], []
        for j, (res, lab, col, mk) in enumerate(sets):
            xi = np.array([revs.index(r) for r in res if key in res[r]])
            v = np.array([res[r][key] for r in res if key in res[r]])
            y, e = v[:, 0] * scale, err(v[:, 1] * scale, v[:, 2] * scale)
            off = (j - (len(sets) - 1) / 2) * 0.16
            a.errorbar(xi + off, y, e, fmt=mk, color=col, ms=6, capsize=2.5, lw=1.4, label=lab)
            m, sd, c2 = weighted_stats(y, e.mean(axis=0))
            a.axhline(m, color=col, lw=1, ls=":")
            print(f"  {lab} | {key}: weighted mean {m:.5g}, rms scatter {sd:.3g} ({100 * sd / abs(m):.2f}%), "
                  f"chi2/dof {c2:.1f}")
            allv.append(y)
            alle.append(e)
        style_axis(a, "revolution", unit, t)
        a.set_xticks(x)
        a.set_xticklabels(revs, rotation=60, fontsize=8.5)
        lo, hi = min(v.min() for v in allv), max(v.max() for v in allv)
        pad = 0.15 * (hi - lo) + max(e.max() for e in alle)
        a.set_ylim(lo - pad, hi + pad)
    if len(sets) > 1:
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.035))
    finish(fig, outdir, "fig_per_revolution.png",
           "Crab fitted revolution by revolution",
           "Dotted line: weighted mean. Error bars are the statistical 68% intervals only; the spread "
           "between revolutions is the empirical systematic uncertainty.", dpi,
           bottom=0.10 if len(sets) > 1 else 0.03)


def fig_posteriors(items, outdir, dpi):
    q = {}
    for lab, p in items:
        q[lab] = chain_quantities(need_file(p, "MultiNest chain"))
    fig, ax = three_panel(figsize=(12.5, 3.9))
    styles = ["-", "--", "-.", ":", "-", "--"]
    for a, (key, scale, unit, t) in zip(ax, [
            (K_N100, 1e4, "flux density at 100 keV  [1e-4 ph/cm²/s/keV]", "Flux"),
            (K_IDX100, 1.0, "photon index at 100 keV", "Spectral slope"),
            (K_EF, 1e8, "energy flux 30–500 keV  [1e-8 erg/cm²/s]", "Energy flux")]):
        allx = np.concatenate([q[l][key] for l in q]) * scale
        lo, hi = np.percentile(allx, [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        for j, lab in enumerate(q):
            s = q[lab][key] * scale
            a.hist(s, bins=bins, density=True, histtype="step", lw=1.8, color=COLORS[j % 6],
                   ls=styles[j % 6], label=lab)
            p16, p50, p84 = np.percentile(s, [16, 50, 84])
            print(f"  {lab} | {key}: {p50:.5g} (-{p50 - p16:.2g}/+{p84 - p50:.2g}) [scaled by {scale:g}]")
        style_axis(a, unit, "posterior density", t)
        a.set_yticks([])
    ax[0].legend(frameon=False, fontsize=8.5)
    finish(fig, outdir, "fig_posteriors.png",
           "Posterior distributions of the derived quantities",
           "If the curves of different settings overlap, the setting does not change the result.", dpi)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Draw the report figures from your own output files.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--sweep-nchannels", metavar="FILE")
    ap.add_argument("--sweep-binning", metavar="FILE")
    ap.add_argument("--batches-one", metavar="LOG")
    ap.add_argument("--batches-two", metavar="LOG")
    ap.add_argument("--label-one", default="Crab only (1 source)")
    ap.add_argument("--label-two", default="Crab fitted together with the pulsar")
    ap.add_argument("--title", default="Batches of one revolution")
    ap.add_argument("--per-revolution", metavar="JSON_OR_TABLE")
    ap.add_argument("--per-revolution-two", metavar="JSON_OR_TABLE")
    ap.add_argument("--label-rev-one", default="Crab only (1 source)")
    ap.add_argument("--label-rev-two", default="Crab fitted together with the pulsar")
    ap.add_argument("--posterior", action="append", default=[], metavar="LABEL=CHAINFILE")
    a = ap.parse_args()

    did = False
    if a.sweep_nchannels:
        fig_nchannels(a.sweep_nchannels, a.outdir, a.dpi); did = True
    if a.sweep_binning:
        need_file(a.sweep_binning, "screen output or summary table of sweep_binning.py")
        raw = open(a.sweep_binning, encoding="utf-8", errors="replace").read()
        if re.search(r"^--- size-?\d+ batch \(clusters:", raw, re.M):
            fig_binning_log(a.sweep_binning, a.outdir, a.dpi)      # per-batch results, like for like
        else:
            fig_binning(a.sweep_binning, a.outdir, a.dpi)           # summary table only
        did = True
    if a.batches_one or a.batches_two:
        if not (a.batches_one and a.batches_two):
            sys.exit("ERROR: give both --batches-one and --batches-two")
        fig_batches(a.batches_one, a.batches_two, a.label_one, a.label_two, a.title, a.outdir, a.dpi)
        did = True
    if a.per_revolution:
        fig_per_revolution(a.per_revolution, a.per_revolution_two, a.label_rev_one, a.label_rev_two,
                           a.outdir, a.dpi); did = True
    if a.posterior:
        items = []
        for s in a.posterior:
            if "=" not in s:
                sys.exit(f"ERROR: --posterior needs LABEL=FILE, got '{s}'")
            lab, p = s.split("=", 1)
            items.append((lab, p))
        fig_posteriors(items, a.outdir, a.dpi); did = True
    if not did:
        ap.print_help()


if __name__ == "__main__":
    main()
