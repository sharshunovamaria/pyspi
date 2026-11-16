"""
Per-pointing profile of one revolution, in time order, to look for a step.

For every pointing of the revolution (rows of <base_dir>/<rev>/pointing.fits)
it prints: pointing id, start time, number of live detectors (PySPI),
mean livetime per detector, count rates in four energy bands (all detectors
summed / summed livetime), the ratio of the 30-50 keV rate to the 100-200 keV
rate (a drop in this ratio = less low-energy signal), and the Crab position in
the SPI frame (lon, lat) from the geometry file currently in pointing_data.

Usage:  python rev_pointing_profile.py config.yaml 1019
"""
import sys, os, io, contextlib
import numpy as np, yaml
from astropy.table import Table
sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_needed_ids
from pyspi.utils.livedets import get_live_dets
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.io.package_data import get_path_of_external_data_dir

cfg = yaml.safe_load(open(sys.argv[1]))
rev = sys.argv[2].zfill(4)
def _find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        for v in o.values():
            r = _find(v, k)
            if r is not None: return r
base = _find(cfg, 'base_dir') or '.'
RA = _find(cfg, 'rightascension'); DEC = _find(cfg, 'declination')
RA = RA['default'] if isinstance(RA, dict) else RA
DEC = DEC['default'] if isinstance(DEC, dict) else DEC
pdir = os.path.join(get_path_of_external_data_dir(), 'pointing_data')
path = os.path.join(base, rev)
t = Table.read(os.path.join(path, 'pointing.fits'))
bands = [(30, 50), (50, 100), (100, 200), (200, 500)]

print(f"{'ptid':>9} {'start':>14} {'nlive':>5} {'livetime[s]':>11} "
      + " ".join(f"{a}-{b}keV".rjust(11) for a, b in bands) + f" {'r30-50/100-200':>14} {'lon':>8} {'lat':>7}")
seen = set()
for r in t:
    ptid = str(r['PTID_ISOC'])
    if ptid[:4] != rev or ptid in seen:
        continue
    seen.add(ptid)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ts, lt, eb, cnt = extract_pointing_info(path, ptid)
        nlive = len(get_live_dets(time=ts, event_types=["single"]))
        tot_lt = lt.sum()
        rates = []
        for a, b in bands:
            m = (eb[:-1] >= a) & (eb[1:] <= b)
            rates.append(cnt[:, m].sum() / tot_lt if tot_lt > 0 else np.nan)
        ratio = rates[0] / rates[2] if rates[2] else np.nan
        try:
            m3 = np.array(SPIPointing(os.path.join(pdir, find_needed_ids(ts), 'sc_orbit_param.fits.gz')).sc_matrix[10])
            lon, lat = transform_icrs_to_spi(RA, DEC, m3)
        except Exception:
            lon = lat = np.nan
        print(f"{ptid:>9} {ts:>14} {nlive:>5} {lt.mean():11.0f} "
              + " ".join(f"{x:11.3f}" for x in rates) + f" {ratio:14.3f} {lon:8.2f} {lat:7.2f}")
    except Exception as e:
        print(f"{ptid:>9} skipped ({type(e).__name__}: {e})")
