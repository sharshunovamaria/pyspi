import sys, os, re, json, copy, pickle, subprocess, time
import numpy as np
import yaml


BASE = sys.argv[1] if len(sys.argv) > 1 else "config_joint.yaml"
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
CACHE = f"per_revolution_results{TAG}.json"
cfg0 = yaml.safe_load(open(BASE))
cfg0['fitting']['only_size'] = 4
cfg0['fitting']['max_clusters'] = None
cfg0['fitting']['batch_size'] = None



DERIVED_RE = re.compile(r"^\s*DERIVED (.+?):\s*([-\d.eE+]+) -([-\d.eE+]+) \+([-\d.eE+]+)")
SRC_RE = re.compile(r"^\s*DERIVED\[(.+?)\] (.+?):\s*([-\d.eE+]+) -([-\d.eE+]+) \+([-\d.eE+]+)")
KEYS = ["N(100keV) [ph/cm2/s/keV]", "photon index @100keV", "energy flux 30-500keV [erg/cm2/s]"]



clusters = pickle.load(open("clusters.pickle", "rb"))
revs = {}
for c in clusters:
    if len(c) == 4:
        revs.setdefault(str(c[0][0])[:4], 0)
        revs[str(c[0][0])[:4]] += 1
print("size-4 clusters per revolution:", dict(sorted(revs.items()))) #before dropping usefull ones


res = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
for rev in sorted(revs):
    if rev in res and res[rev].get("ok"):
        print(f"rev {rev}: cached, skipping")
        continue
    cfg = copy.deepcopy(cfg0)
    cfg['fitting']['only_revolution'] = rev
    cfg['output']['folder'] = f"results_rev_{rev}{TAG}"
    cfg['output']['overwrite'] = True
    tmp = f"_cfg_rev_{rev}{TAG}.yaml"
    yaml.safe_dump(cfg, open(tmp, "w"))
    print(f"\n=== revolution {rev} ({revs[rev]} clusters) ===")
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "run_analysis.py", tmp], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in proc.stdout:
        out.append(line)
        if any(k in line for k in ("only_revolution", "max_offaxis_deg", "DERIVED", "Traceback", "Error", "Killed")):
            print(line, end="")
    proc.wait()
    d, d_src = {}, {}
    for line in out:
        m = DERIVED_RE.match(line)
        if m:
            d[m.group(1)] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        m = SRC_RE.match(line)
        if m:
            d_src.setdefault(m.group(1), {})[m.group(2)] = [float(m.group(3)), float(m.group(4)), float(m.group(5))]
    n_cl = next((int(re.search(r"(\d+) usable cluster", l).group(1)) for l in out if "only_revolution=" in l), 0)
    n_off = next((int(re.search(r"(\d+) cluster\(s\) kept", l).group(1)) for l in out if "max_offaxis_deg=" in l), None)
    if n_off is not None:
        n_cl = n_off          #clusters left AFTER the off-axis cut
    res[rev] = {"ok": proc.returncode == 0 and bool(d), "minutes": (time.time() - t0) / 60,
                "n_clusters": n_cl, "derived": d, "other_sources": d_src}
    json.dump(res, open(CACHE, "w"), indent=1)




print("\n Summary per revolution: ")
print(f"{'rev':>5} {'clust':>5} | " + " | ".join(KEYS))
rows = []
for rev in sorted(res):
    r = res[rev]
    if not r["ok"]:
        print(f"{rev:>5} {r['n_clusters']:>5} | FAILED or no clusters")
        continue
    cells = []
    for k in KEYS:
        m, lo, hi = r["derived"][k]
        cells.append(f"{m:.4g} (-{lo:.2g}/+{hi:.2g})")
    print(f"{rev:>5} {r['n_clusters']:>5} | " + " | ".join(cells))
    for sname, dd in r.get("other_sources", {}).items():
        print(f"{'':>11}   [{sname}] N(100keV) {dd['N(100keV) [ph/cm2/s/keV]'][0]:.3g}, "
              f"energy flux {dd['energy flux 30-500keV [erg/cm2/s]'][0]:.3g}")
    rows.append((rev, r))




print("\nScatter vs quoted errors")
for k in KEYS:
    v = np.array([r["derived"][k][0] for _, r in rows])
    e = np.array([0.5 * (r["derived"][k][1] + r["derived"][k][2]) for _, r in rows])
    if len(v) < 3:
        continue
    w = 1 / e**2
    mean = np.sum(w * v) / np.sum(w)
    chi2 = np.sum(((v - mean) / e) ** 2)
    print(f"{k}: weighted mean {mean:.5g}; rms scatter {np.std(v, ddof=1):.3g} "
          f"({100*np.std(v, ddof=1)/abs(mean):.2f}%); typical quoted error {np.median(e):.2g} "
          f"({100*np.median(e)/abs(mean):.2f}%); chi2/dof = {chi2/(len(v)-1):.1f}")

