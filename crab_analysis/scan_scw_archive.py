"""
Scan the raw SCW archive folder  <base_dir>/scw/<rev>/<id>.001/  for genuine
sc_orbit_param.fits.gz files.

For every science window it reports
  - checksum (genuine files are all different),
  - Crab lon/lat in the SPI frame from PySPI,
  - if swg.fits carries RA_SPIX/DEC_SPIX/RA_SPIZ/DEC_SPIZ: the angle between
    those axes and the axes PySPI derives from the genuine orbit file
    (this tests the assumption behind build_geometry_from_pointing.py).
Per revolution it prints a summary table.

--install   copy each genuine file to  <PYSPI>/pointing_data/<id>/  (id = folder
            name without ".001") unless a genuine, different-checksum file is
            already there; spi_gti / spi_oper / spi_science_hk are symlinked
            (they only have to exist).

Usage:
    python scan_scw_archive.py config.yaml
    python scan_scw_archive.py config.yaml --install
"""
import sys, os, glob, hashlib, shutil, collections
import numpy as np
import yaml
import astropy.io.fits as fits

sys.path.insert(0, '.')
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.io.package_data import get_path_of_external_data_dir

INSTALL = '--install' in sys.argv
cfg_path = next((a for a in sys.argv[1:] if not a.startswith('--')), 'config.yaml')
cfg = yaml.safe_load(open(cfg_path))


def _find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


base_dir = _find(cfg, 'base_dir') or '.'
RA = _find(cfg, 'rightascension')
DEC = _find(cfg, 'declination')
RA = RA['default'] if isinstance(RA, dict) else RA
DEC = DEC['default'] if isinstance(DEC, dict) else DEC
scw_root = os.path.join(base_dir, 'scw')
ext = get_path_of_external_data_dir()
pdir = os.path.join(ext, 'pointing_data')
FN = 'sc_orbit_param.fits.gz'


def md5(p):
    with open(p, 'rb') as fh:
        return hashlib.md5(fh.read()).hexdigest()[:10]


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def swg_axes(path):
    """RA/DEC_SPIX/SPIZ from any header of swg.fits, else None."""
    keys = ['RA_SPIX', 'DEC_SPIX', 'RA_SPIZ', 'DEC_SPIZ']
    try:
        with fits.open(path) as hd:
            for h in hd:
                if all(k in h.header for k in keys):
                    return [float(h.header[k]) for k in keys]
    except Exception:
        pass
    return None


dirs = sorted(glob.glob(os.path.join(scw_root, '*', '*.001')))
print(f"{len(dirs)} science-window folders under {scw_root}\n")
if not dirs:
    sys.exit(1)

rec = []
for d in dirs:
    sid = os.path.basename(d)[:-4]
    f = os.path.join(d, FN)
    if not os.path.exists(f):
        continue
    try:
        sp = SPIPointing(f)
        m = np.array(sp.sc_matrix[10])
        lon, lat = transform_icrs_to_spi(RA, DEC, m)
        ang = np.nan
        axes = swg_axes(os.path.join(d, 'swg.fits'))
        if axes is not None:
            ax = np.degrees(np.arccos(np.clip(np.dot(unit(axes[0], axes[1]), m[0]), -1, 1)))
            az = np.degrees(np.arccos(np.clip(np.dot(unit(axes[2], axes[3]), m[2]), -1, 1)))
            ang = max(ax, az)
        rec.append((sid, d, md5(f), float(lon), float(lat), ang, len(sp.sc_matrix)))
    except Exception as e:
        print(f"  {sid}: unreadable ({type(e).__name__}: {e})")

by_rev = collections.defaultdict(list)
for r in rec:
    by_rev[r[0][:4]].append(r)

print(f"{'rev':>5} {'scw':>5} {'distinct md5':>13} {'lon range':>22} {'lat range':>22} {'max swg-vs-orbit axis diff (deg)':>34}")
for rev in sorted(by_rev):
    rr = by_rev[rev]
    lon = np.array([r[3] for r in rr]); lat = np.array([r[4] for r in rr])
    ang = np.array([r[5] for r in rr])
    angs = 'n/a (no axes in swg.fits)' if np.all(np.isnan(ang)) else f"{np.nanmax(ang):.4f}"
    print(f"{rev:>5} {len(rr):>5} {len({r[2] for r in rr}):>13} "
          f"{lon.min():9.2f}..{lon.max():9.2f}  {lat.min():9.2f}..{lat.max():9.2f} {angs:>34}")

print("\nGenuine files have as many distinct checksums as science windows. "
      "If swg-vs-orbit differences are well below 0.1 deg, the pointing.fits-based fallback "
      "is a good approximation.")

if INSTALL:
    n = 0
    for sid, d, m5, *_ in rec:
        dst = os.path.join(pdir, sid)
        os.makedirs(dst, exist_ok=True)
        tgt = os.path.join(dst, FN)
        if os.path.exists(tgt) and md5(tgt) == m5:
            continue
        shutil.copyfile(os.path.join(d, FN), tgt)
        for o in ['spi_gti.fits.gz', 'spi_oper.fits.gz', 'spi_science_hk.fits.gz']:
            s, t = os.path.join(d, o), os.path.join(dst, o)
            if os.path.exists(s) and not os.path.exists(t):
                try:
                    os.symlink(s, t)
                except OSError:
                    if o != 'spi_oper.fits.gz':      # big; existence only
                        shutil.copyfile(s, t)
        n += 1
    print(f"\ninstalled/updated {n} genuine geometry files in {pdir}")
