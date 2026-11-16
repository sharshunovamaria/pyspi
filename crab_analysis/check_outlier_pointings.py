"""
Flags pointings whose count rate (total counts / total livetime) deviates from
the median of their cluster by more than THRESH. The background estimate
assumes the same background rate in every pointing of a cluster, so such
pointings (flares, belt passages, bad data) can bias the fit.

Usage:  python check_outlier_pointings.py [threshold=0.25]
Writes outlier_pointings.txt (one pointing id per line).
"""
import sys, io, pickle, contextlib
import numpy as np
sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info

THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
clusters = pickle.load(open("clusters.pickle", "rb"))
flag, n_ptg, per_rev = [], 0, {}
for ci, c in enumerate(clusters):
    rates = []
    for p_id, path in c:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _, t_el, _, counts = extract_pointing_info(path, p_id)
            lt = float(np.sum(np.asarray(t_el)))
            rates.append((str(p_id), counts.sum() / lt if lt > 0 else np.nan))
        except Exception:
            rates.append((str(p_id), np.nan))
    r = np.array([x[1] for x in rates])
    med = np.nanmedian(r) if np.isfinite(r).any() else np.nan
    for (pid, rate) in rates:
        n_ptg += 1
        per_rev.setdefault(pid[:4], [0, 0])[0] += 1
        if not np.isfinite(rate) or not np.isfinite(med) or med <= 0 or abs(rate / med - 1) > THRESH:
            flag.append((ci, pid, rate, med))
            per_rev[pid[:4]][1] += 1
print(f"{n_ptg} pointings checked, {len(flag)} flagged (|rate/median - 1| > {THRESH}, or no usable rate)")
print("per revolution (checked, flagged):", {k: tuple(v) for k, v in sorted(per_rev.items())})
for ci, pid, rate, med in flag[:40]:
    print(f"  cluster {ci:3d} ptg {pid}: rate {rate:.4g} vs cluster median {med:.4g}")
open("outlier_pointings.txt", "w").write("\n".join(p for _, p, _, _ in flag) + "\n")
print("written outlier_pointings.txt")
