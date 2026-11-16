"""
Geometry-only scan (NO fit): how many size-4 clusters of every revolution survive an
off-axis cut at different thresholds?  Tells you which revolutions would change if you
moved max_offaxis_deg, before spending hours on fits.

The angle is the angle between the SPI pointing axis and the target (first source), computed
exactly as in run_analysis.py (pointing_data geometry, sc_matrix[10]).

Usage:
    python offaxis_scan.py config_two_sources.yaml            # table for all revolutions
    python offaxis_scan.py config_two_sources.yaml 1593       # + every cluster of rev 1593
Needs clusters.pickle in the current folder.
"""
import sys, os, pickle, io, contextlib
import numpy as np, yaml
sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_needed_ids
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.io.package_data import get_path_of_external_data_dir

THRESHOLDS = [6, 8, 10, 12, 15, 20, 30]
cfg = yaml.safe_load(open(sys.argv[1]))
detail_revs = {r.zfill(4) for r in sys.argv[2:]}
if cfg.get('sources'):
    RA, DEC = cfg['sources'][0]['ra'], cfg['sources'][0]['dec']
else:
    RA, DEC = cfg['rightascension']['default'], cfg['declination']['default']
pdir = os.path.join(get_path_of_external_data_dir(), 'pointing_data')

_cache = {}
def offaxis(p_id, path):
    if p_id in _cache:
        return _cache[p_id]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ts = extract_pointing_info(path, p_id)[0]
        m3 = np.array(SPIPointing(os.path.join(pdir, find_needed_ids(ts),
                                               'sc_orbit_param.fits.gz')).sc_matrix[10])
        lon, lat = transform_icrs_to_spi(RA, DEC, m3)
        c = np.cos(np.radians(lat)) * np.cos(np.radians(lon))
        a = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    except Exception:
        a = float('inf')
    _cache[p_id] = a
    return a

clusters = pickle.load(open('clusters.pickle', 'rb'))
by_rev = {}
for c in clusters:
    if len(c) == 4:
        by_rev.setdefault(str(c[0][0])[:4], []).append(c)

print(f"target RA={RA}, Dec={DEC}; size-4 clusters kept when the cut is <= X deg")
print(f"{'rev':>5} {'all':>4} | " + " ".join(f"{t:>4}" for t in THRESHOLDS) + " | no geometry")
for rev in sorted(by_rev):
    mx = [max(offaxis(str(p), path) for p, path in c) for c in by_rev[rev]]
    mx = np.array(mx)
    kept = [int(np.sum(mx <= t)) for t in THRESHOLDS]
    nogeo = int(np.sum(~np.isfinite(mx)))
    print(f"{rev:>5} {len(mx):>4} | " + " ".join(f"{k:>4}" for k in kept) + f" | {nogeo}")
    if rev in detail_revs:
        for c, a in zip(by_rev[rev], mx):
            print(f"        {[str(p) for p, _ in c]}  max off-axis {a:6.1f} deg")

print("\nA revolution whose numbers are identical for 8, 10 and 12 (and 15) does not depend on the "
      "exact threshold in that range; only differing columns need a new fit.")
