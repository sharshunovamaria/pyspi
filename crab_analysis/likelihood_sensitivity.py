"""
Diagnostic: can the data actually SEE the Crab?

Why this exists: in the joint fit, the posteriors for alpha, xp and beta
came out identical to their PRIORS (mean +/- std of -1.05+/-0.47,
117+/-77, -3.00+/-0.59 vs prior values -1.10+/-0.46, 117+/-75,
-3.00+/-0.58) and MultiNest stopped after only ~965 likelihood
evaluations. Both mean the likelihood is (nearly) flat: the data do not
distinguish between very different spectra. This script measures that
directly instead of guessing:

  1. Expected source counts vs. background counts at the literature
     Crab flux (S/B per pointing).
  2. Log-likelihood as a function of K (Crab normalization), other
     parameters fixed: if ln L barely changes between K ~ 0 and
     K = literature value, the pipeline is blind to the source.
  3. The same for the spectral shape parameters.

It builds the real MultinestClusterFit object (same code, same data,
same response matrices as the real run) but intercepts the call to
MultiNest so that nothing is sampled -- it only evaluates the
likelihood function the fit would have used.

Usage:
    python likelihood_sensitivity.py config.yaml [n_clusters=8] [rebin_factor=10]
"""
import sys, os, pickle
import numpy as np
import yaml

sys.path.insert(0, '.')
import astromodels as am
from astromodels import Model, PointSource, Log_uniform_prior, Uniform_prior

import MultinestClusterFit as MCF
from MultinestClusterFit import (MultinestClusterFit, extract_pointing_info,
                                 powerlaw_binned_spectrum)

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
N_CLUSTERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
FACTOR = int(sys.argv[3]) if len(sys.argv) > 3 else 10

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# ---------------- same Band model / priors as run_analysis.py ----------------
spectrum = am.Band()
spectrum.K.bounds = (1e-8, 1.0)
spectrum.xp.bounds = (30.0, 300.0)
spectrum.alpha.bounds = (-1.9, -0.3)
spectrum.beta.bounds = (-4.0, -2.0)
spectrum.piv = 100.0
spectrum.K.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1.0)
spectrum.xp.prior = Log_uniform_prior(lower_bound=30.0, upper_bound=300.0)
spectrum.alpha.prior = Uniform_prior(lower_bound=-1.9, upper_bound=-0.3)
spectrum.beta.prior = Uniform_prior(lower_bound=-4.0, upper_bound=-2.0)
source = PointSource(config['source']['name'],
                     ra=config['rightascension']['default'],
                     dec=config['declination']['default'],
                     spectral_shape=spectrum)
model = Model(source)

# ---------------- clusters: same usability filter as run_analysis.py ----------------
with open("clusters.pickle", "rb") as f:
    all_clusters = pickle.load(f)

usable = []
for cluster in all_clusters:
    total, zero_live = 0.0, False
    for p_id, path in cluster:
        try:
            _, t_el, _, c = extract_pointing_info(path, p_id)
            total += c.sum()
            if np.all(np.asarray(t_el) <= 0):
                zero_live = True
        except Exception:
            pass
    if total > 0 and not zero_live and len(cluster) == 4:
        usable.append(cluster)
    if len(usable) >= N_CLUSTERS:
        break
print(f"Using {len(usable)} usable size-4 clusters, rebin factor {FACTOR}")


def binning(energy_bins, counts, energy_range=None):
    lo, hi = 30.0, 500.0
    edges = np.asarray(energy_bins, dtype=float)
    i0 = int(np.argmax(edges >= lo - 1e-3))
    i1 = int(len(edges) - 1 - np.argmax(edges[::-1] <= hi + 1e-3))
    n_groups = (i1 - i0) // FACTOR
    i1u = i0 + n_groups * FACTOR
    sel = np.asarray(counts)[:, i0:i1u]
    return edges[i0:i1u + 1:FACTOR], sel.reshape(sel.shape[0], n_groups, FACTOR).sum(axis=2)


emod = np.geomspace(config['energyrange']['emin'], config['energyrange']['emax'],
                    config['fitting'].get('n_channels', 20) + 1)

# ---------------- intercept MultiNest: grab the likelihood, don't sample ----------------
class _Captured(Exception):
    pass

_captured = {}

def _fake_run(loglike, prior, n_dims, n_params, **kwargs):
    _captured['loglike'] = loglike
    raise _Captured()

MCF.pymultinest.run = _fake_run
os.makedirs("sensitivity_tmp", exist_ok=True)
try:
    MultinestClusterFit(pointings=tuple(usable), source_model=model,
                        energy_range=tuple(config['energyrange']['default']),
                        emod=emod, binning_func=binning,
                        folder="sensitivity_tmp", n_live_points=50)
except _Captured:
    pass

loglike = _captured['loglike']
cells = dict(zip(loglike.__code__.co_freevars,
                 [c.cell_contents for c in loglike.__closure__]))
fit = cells['self']
names = list(fit._source_model.free_parameters.keys())
print("free parameters (order used below):", names)

# Crab-like reference shape: photon index ~2 up to a break, then steeper.
# (as far as I know the Crab photon index is ~ -2.1 in this band; the
# Band 'alpha' prior stops at -1.9, so -1.9 is the closest allowed value.)
REF = dict(alpha=-1.9, xp=100.0, beta=-2.3)
K_LIT = 7.52e-4


def lnL(K, alpha=REF['alpha'], xp=REF['xp'], beta=REF['beta']):
    return float(loglike(np.array([K, alpha, xp, beta], dtype=float)))


# ---------------- 1. expected source vs background counts ----------------
for i, p in enumerate(fit._source_model.free_parameters.values()):
    p.value = [K_LIT, REF['alpha'], REF['xp'], REF['beta']][i]
spec = fit._source_model.sources[config['source']['name']](fit._emod)
sb = powerlaw_binned_spectrum(fit._emod, spec)

print(f"\n=== 1. Expected Crab counts at K={K_LIT:g} vs. total counts (first 3 clusters) ===")
print(f"{'cluster':>7} {'ptg':>3} {'source cts':>12} {'total cts':>12} {'S/B':>10}")
for c in range(min(3, len(usable))):
    for p in range(4):
        S = 0.0
        for d in range(len(fit._dets[c])):
            R = fit._resp_mats[c][0][p][d]            # (e_in, e_out)
            S += fit._t_elapsed[c][p][d] * np.dot(sb, R).sum()
        B = fit._counts[c][p].sum()
        print(f"{c:7d} {p:3d} {S:12.1f} {B:12.0f} {S/B:10.4f}")

# ---------------- 2. ln L versus K ----------------
print(f"\n=== 2. ln L vs K (alpha,xp,beta fixed = {REF['alpha']}, {REF['xp']}, {REF['beta']}) "
      f"over {len(usable)} clusters ===")
base = lnL(1e-8)
print(f"{'K':>10} {'lnL - lnL(K=1e-8)':>22}")
for K in [1e-8, 1e-6, 1e-5, 1e-4, 3e-4, K_LIT, 1.5e-3, 3e-3, 1e-2, 3e-2]:
    print(f"{K:10.2e} {lnL(K) - base:22.2f}")

# ---------------- 3. shape sensitivity at literature K ----------------
print(f"\n=== 3. ln L vs shape parameters at K={K_LIT:g} (relative to reference shape) ===")
ref = lnL(K_LIT)
for a in (-1.9, -1.5, -1.0, -0.5):
    print(f"  alpha={a:5.1f}: {lnL(K_LIT, alpha=a) - ref:12.2f}")
for x in (30.0, 100.0, 300.0):
    print(f"  xp   ={x:5.0f}: {lnL(K_LIT, xp=x) - ref:12.2f}")
for b in (-4.0, -3.0, -2.0):
    print(f"  beta ={b:5.1f}: {lnL(K_LIT, beta=b) - ref:12.2f}")

print("""
How to read this: nested sampling needs ln L to change by more than a few
units across the prior to find structure. If the K scan changes by only
~1 or less between K~0 and the literature value, and the shape scans
change by less than ~1, the likelihood is flat -> the fit cannot see the
Crab and every posterior just returns the prior. If instead ln L changes
by tens or hundreds, the likelihood IS informative and something else
(e.g. sampler settings) is wrong.""")
