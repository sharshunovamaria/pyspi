import sys, os, io, glob, shutil, tempfile, contextlib
import numpy as np
import yaml
import astropy.io.fits as fits
from astropy.table import Table
sys.path.insert(0, '.')

from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_needed_ids
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.geometry import cart2polar, polar2cart
from pyspi.io.package_data import get_path_of_external_data_dir



APPLY = '--apply' in sys.argv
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
ext = get_path_of_external_data_dir()
pdir = os.path.join(ext, 'pointing_data')
FN = 'sc_orbit_param.fits.gz'
OTHERS = ['spi_oper.fits.gz', 'spi_science_hk.fits.gz', 'spi_gti.fits.gz']




_tmp = SPIPointing.__new__(SPIPointing)
_tmp._open_misalignment_matrix()
MIS = np.array(_tmp._misalignment_matrix, dtype=float)
MIS_INV = np.linalg.inv(MIS)
print(f"misalignment matrix error: {np.abs(MIS @ MIS.T - np.eye(3)).max():.2e}")



def spi_matrix(ra_x, dec_x, ra_z, dec_z):
    x = np.array(polar2cart(float(ra_x), float(dec_x)), dtype=float)
    z = np.array(polar2cart(float(ra_z), float(dec_z)), dtype=float)
    y = np.cross(x, -z)      
    return np.vstack([x, y, z]), float(np.dot(x, z))



def write_synthetic(path, m_spi):
    m_sc = MIS_INV @ m_spi
    scx = cart2polar(m_sc[0]); scz = cart2polar(m_sc[2])
    n = 12
    cols = [fits.Column(name='RA_SCX', format='D', array=np.full(n, float(scx[0]))),
            fits.Column(name='DEC_SCX', format='D', array=np.full(n, float(scx[1]))),
            fits.Column(name='RA_SCZ', format='D', array=np.full(n, float(scz[0]))),
            fits.Column(name='DEC_SCZ', format='D', array=np.full(n, float(scz[1])))]
    hdu = fits.BinTableHDU.from_columns(cols, name='INTL-ORBI-SCP')
    prim = fits.PrimaryHDU()
    prim.header['SYNTHGEO'] = ('pointing.fits', 'synthetic geometry, NOT an archive file')
    fits.HDUList([prim, hdu]).writeto(path, overwrite=True)

template = None
for d in sorted(glob.glob(os.path.join(pdir, '*'))):
    if all(os.path.exists(os.path.join(d, f)) for f in OTHERS):
        template = d
        break


rows = []   
fail = {}

for rev in sorted(d for d in os.listdir(base_dir)
                  if len(d) == 4 and d.isdigit() and os.path.isdir(os.path.join(base_dir, d))):
    path = os.path.join(base_dir, rev)
    try:
        t = Table.read(os.path.join(path, 'pointing.fits'))
    except Exception as e:
        fail[rev] = f"no pointing.fits ({e})"
        continue
    need = ['PTID_ISOC', 'RA_SPIX', 'DEC_SPIX', 'RA_SPIZ', 'DEC_SPIZ']
    if any(c not in t.colnames for c in need):
        fail[rev] = f"missing columns, have {t.colnames}"
        continue
    n_ok = n_bad = 0
    for r in t:
        ptid = str(r['PTID_ISOC'])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ts, _, _, _ = extract_pointing_info(path, ptid)
            pid12 = find_needed_ids(ts)
            m, dot = spi_matrix(r['RA_SPIX'], r['DEC_SPIX'], r['RA_SPIZ'], r['DEC_SPIZ'])
            rows.append((rev, ptid, pid12, m, dot))
            n_ok += 1
        except Exception:
            n_bad += 1
    print(f"rev {rev}: {n_ok} pointings with usable data, {n_bad} skipped (because no matching time)")


if not rows:
    print("nothing usable found", fail)
    sys.exit(1)


dots = np.array([r[4] for r in rows])
ang = np.degrees(np.arccos(np.clip(dots, -1, 1)))
print(f"\n{len(rows)} pointings. Angle between SPI X and Z axes: "
      f"min {ang.min():.4f}, max {ang.max():.4f} deg (should be 90.000)")
bad_orth = np.abs(ang - 90) > 0.05
if bad_orth.any():
    print(f"Aborting")
    sys.exit(2)



dup = len(rows) - len({r[2] for r in rows})
if dup:
    print(f"NOTE!!! {dup} rows share a PySPI id with a later row, the last row of each id is used")
rows = list({r[2]: r for r in rows}.values())
print("Distinct source geometry per pointing: "
      f"{len({tuple(np.round(r[3][0], 5)) for r in rows})} distinct X axes of {len(rows)}")


if not APPLY:
    print("\nDry run only")
    sys.exit(0)


written, skipped_genuine, worst = [], 0, 0.0
for rev, ptid, pid12, m, dot in rows:
    d = os.path.join(pdir, pid12)
    f = os.path.join(d, FN)
    if os.path.exists(f):
        try:
            with fits.open(f) as hd:
                if 'SYNTHGEO' not in hd[0].header:
                    skipped_genuine += 1      # keep real files
                    continue
        except Exception:
            pass
    os.makedirs(d, exist_ok=True)
    write_synthetic(f, m)
    back = np.array(SPIPointing(f).sc_matrix[10])
    err = float(np.abs(back - m).max())
    worst = max(worst, err)
    if err > 1e-5:
        print(f"!!! round trip error {err:.2e} for {pid12}; removing")
        os.remove(f)
        continue
    for o in OTHERS:
        if not os.path.exists(os.path.join(d, o)) and template:
            src = os.path.join(template, o)
            try:
                os.symlink(src, os.path.join(d, o))
            except OSError:
                shutil.copyfile(src, os.path.join(d, o))
    written.append(pid12)


with open('synthetic_geometry_ids.txt', 'w') as fh:
    fh.write("\n".join(written) + "\n")
print(f"\nwrote {len(written)} geometry files, kept {skipped_genuine} genuine ones")

