"""
Direct test of the pointing.fits-based geometry against genuine orbit files.

For every genuine <base_dir>/scw/<rev>/<id>.001/sc_orbit_param.fits.gz it
  - builds the SPI matrix PySPI derives from the genuine file (row 10),
  - looks up the same pointing (PTID_ISOC = first 8 digits of the id) in
    <base_dir>/<rev>/pointing.fits and takes RA/DEC_SPIX, RA/DEC_SPIZ,
  - prints the angle between the two X axes and the two Z axes, and the Crab
    lon/lat in the SPI frame from both.

Usage:  python validate_synthetic_geometry.py config.yaml
"""
import sys, os, glob
import numpy as np, yaml
from astropy.table import Table
sys.path.insert(0, '.')
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.utils.geometry import polar2cart

cfg = yaml.safe_load(open(next((a for a in sys.argv[1:]), 'config.yaml')))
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

def ang(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))

n = 0
for d in sorted(glob.glob(os.path.join(base, 'scw', '*', '*.001'))):
    f = os.path.join(d, 'sc_orbit_param.fits.gz')
    if not os.path.exists(f):
        continue
    sid = os.path.basename(d)[:-4]; rev = sid[:4]
    m = np.array(SPIPointing(f).sc_matrix[10])
    try:
        t = Table.read(os.path.join(base, rev, 'pointing.fits'))
    except Exception as e:
        print(sid, 'no pointing.fits:', e); continue
    sel = [r for r in t if str(r['PTID_ISOC']) == sid[:8]]
    if not sel:
        print(sid, f"PTID {sid[:8]} not in pointing.fits of rev {rev}"); continue
    r = sel[-1]
    x = np.array(polar2cart(float(r['RA_SPIX']), float(r['DEC_SPIX'])))
    z = np.array(polar2cart(float(r['RA_SPIZ']), float(r['DEC_SPIZ'])))
    y = np.cross(x, -z)
    ms = np.vstack([x, y, z])
    lg = transform_icrs_to_spi(RA, DEC, m); ls = transform_icrs_to_spi(RA, DEC, ms)
    print(f"{sid}: X axis diff {ang(x, m[0]):.4f} deg, Z axis diff {ang(z, m[2]):.4f} deg | "
          f"Crab lon/lat genuine {lg[0]:.3f}/{lg[1]:.3f}  from pointing.fits {ls[0]:.3f}/{ls[1]:.3f}")
    n += 1
print(f"\n{n} genuine files compared. Differences well below 0.1 deg mean the synthetic geometry is good.")
