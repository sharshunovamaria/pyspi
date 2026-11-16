import sys
import numpy as np


_trapz = getattr(np, "trapezoid", None) or np.trapz
PIV = 100.0
KEV_TO_ERG = 1.602176634e-9


def band(E, K, a, xp, b):
    E = np.asarray(E, dtype=float)[None, :]
    K, a, xp, b = (np.asarray(v, dtype=float)[:, None] for v in (K, a, xp, b))
    Ec = (a - b) * xp / (2 + a)
    low = K * (E / PIV) ** a * np.exp(-(2 + a) * E / xp)
    high = K * ((a - b) * xp / ((2 + a) * PIV)) ** (a - b) * np.exp(b - a) * (E / PIV) ** b
    return np.where(E < Ec, low, high)


def q(x):
    lo, med, hi = np.percentile(x, [16, 50, 84])
    return med, med - lo, hi - med



for path in sys.argv[1:]:
    d = np.loadtxt(path)
    K, a, xp, b = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    print(f"\n {path}, {len(d)} samples")
    for name, v in zip(["K", "alpha", "xp", "beta"], [K, a, xp, b]):
        m, lo, hi = q(v)
        print(f"  raw {name:5s} {m:11.5g}  -{lo:.3g} +{hi:.3g}")
    for E in (40.0, 100.0, 300.0):
        f = band([E], K, a, xp, b)[:, 0]
        m, lo, hi = q(f)
        print(f"  N(E={E:5.0f} keV) = {m:.4g}  -{lo:.2g} +{hi:.2g}  ph/cm2/s/keV")
    for E in (40.0, 100.0, 300.0):
        h = 0.01
        f1 = band([E * (1 - h)], K, a, xp, b)[:, 0]
        f2 = band([E * (1 + h)], K, a, xp, b)[:, 0]
        idx = np.log(f2 / f1) / np.log((1 + h) / (1 - h))
        m, lo, hi = q(idx)
        print(f"  photon index at {E:5.0f} keV = {m:.3f}  -{lo:.3f} +{hi:.3f}")
    Eg = np.geomspace(30, 500, 400)
    n = band(Eg, K, a, xp, b)
    ef = _trapz(n * Eg[None, :] * Eg[None, :], np.log(Eg), axis=1) * KEV_TO_ERG
    m, lo, hi = q(ef)
    print(f"energy flux 30-500 keV = {m:.4g}-{lo:.2g} +{hi:.2g}  erg/cm2/s")
