"""
Audit ALL geometry files in pointing_data/ (every revolution, not just the
ones in clusters.pickle).

For every <id>/sc_orbit_param.fits.gz it prints, per revolution:
  - how many files, how many DISTINCT checksums
    (genuine per-pointing files are all different; copies share a checksum)
  - the spread of the Crab position (lon/lat in the SPI frame) over the files
It also lists which revolutions have data folders in base_dir and which of
them appear in clusters.pickle.

Optional:
    --quarantine   move every geometry file whose checksum is shared by more
                   than one pointing id into pointing_data_bad/<id>/ (not
                   deleted), so the clustering sees them as missing and
                   only uses genuine files.

Usage:
    python audit_geometry.py config.yaml
    python audit_geometry.py config.yaml --quarantine
"""
import sys, os, glob, hashlib, pickle, shutil, collections
import numpy as np
import yaml

sys.path.insert(0, '.')
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.io.package_data import get_path_of_external_data_dir

cfg_path = next((a for a in sys.argv[1:] if not a.startswith('--')), 'config.yaml')
QUAR = '--quarantine' in sys.argv
with open(cfg_path) as f:
    config = yaml.safe_load(f)
RA = config['rightascension']['default']
DEC = config['declination']['default']
base_dir = config.get('base_dir', '.')

ext = get_path_of_external_data_dir()
pdir = os.path.join(ext, 'pointing_data')
FN = 'sc_orbit_param.fits.gz'
files = sorted(glob.glob(os.path.join(pdir, '*', FN)))
print(f"{len(files)} geometry files in {pdir}\n")


def md5(p):
    with open(p, 'rb') as fh:
        return hashlib.md5(fh.read()).hexdigest()[:10]


info = {}   # pid -> (md5, lon, lat)
for p in files:
    pid = os.path.basename(os.path.dirname(p))
    try:
        m = md5(p)
        sc = SPIPointing(p).sc_matrix[10]
        lon, lat = transform_icrs_to_spi(RA, DEC, sc)
        info[pid] = (m, float(lon), float(lat))
    except Exception as e:
        info[pid] = ('ERROR', np.nan, np.nan)
        print(f"  {pid}: unreadable ({type(e).__name__}: {e})")

by_rev = collections.defaultdict(list)
for pid in info:
    by_rev[pid[:4]].append(pid)

print(f"{'rev':>5} {'files':>6} {'distinct md5':>13} {'lon range':>22} {'lat range':>22}  verdict")
bad_sums = set()
for rev in sorted(by_rev):
    ids = by_rev[rev]
    sums = [info[i][0] for i in ids]
    nd = len(set(sums))
    lon = np.array([info[i][1] for i in ids]); lat = np.array([info[i][2] for i in ids])
    if len(ids) == 1:
        verdict = 'single file'
    elif nd == 1:
        verdict = 'ALL COPIES (identical)'
    elif nd < 0.9 * len(ids):
        verdict = 'many copies'
    else:
        verdict = 'genuine (all different)'
    print(f"{rev:>5} {len(ids):>6} {nd:>13} "
          f"{np.nanmin(lon):9.2f}..{np.nanmax(lon):9.2f}  {np.nanmin(lat):9.2f}..{np.nanmax(lat):9.2f}  {verdict}")

cnt = collections.Counter(v[0] for v in info.values())
shared = {m for m, c in cnt.items() if c > 1 and m != 'ERROR'}
n_shared = sum(1 for v in info.values() if v[0] in shared)
print(f"\nfiles whose checksum is shared with another pointing: {n_shared} of {len(info)}")

# which revolutions have data and which are in clusters
data_revs = sorted(d for d in os.listdir(base_dir)
                   if len(d) == 4 and d.isdigit() and os.path.isdir(os.path.join(base_dir, d)))
print(f"\nrevolution folders in base_dir: {data_revs}")
if os.path.exists('clusters.pickle'):
    with open('clusters.pickle', 'rb') as f:
        cl = pickle.load(f)
    in_cl = collections.Counter(str(p[0])[:4] for c in cl for p in c)
    print(f"revolutions used in clusters.pickle: {dict(in_cl)}")
    missing = [r for r in data_revs if r not in in_cl]
    print(f"revolution folders NOT in clusters.pickle: {missing}")

if QUAR:
    bad = os.path.join(ext, 'pointing_data_bad')
    n = 0
    for pid, (m, _, _) in info.items():
        if m in shared:
            dst = os.path.join(bad, pid)
            os.makedirs(dst, exist_ok=True)
            shutil.move(os.path.join(pdir, pid, FN), os.path.join(dst, FN))
            n += 1
    print(f"\nmoved {n} shared-checksum geometry files to {bad}")
    print("Now: rm clusters.pickle, then re-run the clustering (run_analysis.py builds it).")
else:
    print("\n(nothing changed; add --quarantine to move the shared-checksum copies aside)")
