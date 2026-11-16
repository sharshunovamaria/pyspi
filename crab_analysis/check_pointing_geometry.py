"""
Diagnostic: do the pointings inside one cluster actually have DIFFERENT
geometry?

Background: the likelihood scan showed ln L is EXACTLY unchanged
(0.00) for K from 1e-8 up to the literature Crab flux. That happens
when the modelled source pattern over the 19 detectors is identical in
all 4 pointings of a cluster, because the per-bin background (fitted
freely) then absorbs the source completely. The source pattern only
differs between pointings if the spacecraft pointing differs, i.e. if
each pointing really uses its OWN sc_orbit_param.fits.gz geometry.

This script prints, for the first clusters (plus one cluster from each
other revolution), for every pointing:
  - which PySPI pointing id the pointing time resolves to
  - which geometry file is used, whether it is a symlink, and a checksum
    (identical checksum + identical target = the same file reused)
  - the Crab position (lon/lat) in the SPI frame computed from that file
    (this is exactly what decides the detector illumination pattern)
  - the spacecraft pointing from pointing.fits for comparison
If all pointings of a cluster show the same lon/lat, their
responses are identical and the cluster carries no source information.

Usage:
    python check_pointing_geometry.py config.yaml [n_first_clusters=3]
"""
import sys, os, pickle, hashlib
import numpy as np
import yaml
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_needed_ids
from pyspi.utils.response.spi_pointing import SPIPointing
from pyspi.utils.response.spi_frame import transform_icrs_to_spi
from pyspi.io.package_data import get_path_of_external_data_dir

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
N_FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 3
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)
RA = config['rightascension']['default']
DEC = config['declination']['default']
crab = SkyCoord(RA * u.deg, DEC * u.deg)

with open("clusters.pickle", "rb") as f:
    clusters = pickle.load(f)

# first N clusters + the first cluster of every other revolution
chosen, seen_revs = [], set()
for i, cl in enumerate(clusters):
    rev = str(cl[0][0])[:4]
    if i < N_FIRST or rev not in seen_revs:
        chosen.append((i, cl))
    seen_revs.add(rev)

ext = get_path_of_external_data_dir()
print(f"PySPI external data dir: {ext}\n")


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        h.update(fh.read())
    return h.hexdigest()[:10]


for ci, cl in chosen:
    print(f"================ cluster {ci}  (size {len(cl)}) ================")
    az_zen = []
    for p_id, path in cl:
        line = f"  ptg {str(p_id)}  data dir: {path}\n"
        try:
            ts, t_el, _, counts = extract_pointing_info(path, p_id)
            pid12 = find_needed_ids(ts)
            gfile = os.path.join(ext, 'pointing_data', pid12, 'sc_orbit_param.fits.gz')
            islink = os.path.islink(gfile)
            real = os.path.realpath(gfile)
            line += (f"     time {ts}  -> PySPI id {pid12}\n"
                     f"     geometry file: {'SYMLINK -> ' + real if islink else 'regular file'}"
                     f"  md5={md5(gfile)}\n")
            sc_matrix = SPIPointing(gfile).sc_matrix[10]
            az, zen = transform_icrs_to_spi(RA, DEC, sc_matrix)
            az_zen.append((float(az), float(zen)))
            line += f"     Crab in SPI frame (from that file): lon={float(az):9.3f}  lat={float(zen):8.3f} deg\n"

            try:
                t = Table.read(os.path.join(path, 'pointing.fits'))
                row = t[np.argwhere(t["PTID_ISOC"] == str(p_id)[:8])[-1][0]]
                pc = SkyCoord(float(row["RA_SPIX"]) * u.deg, float(row["DEC_SPIX"]) * u.deg)
                line += (f"     pointing.fits axis: RA={float(row['RA_SPIX']):.3f} "
                         f"Dec={float(row['DEC_SPIX']):.3f}  "
                         f"(Crab offset {crab.separation(pc).deg:.2f} deg)\n")
            except Exception as e:
                line += f"     (could not read pointing.fits row: {e})\n"
        except Exception as e:
            line += f"     !!! failed: {type(e).__name__}: {e}\n"
        print(line, end="")

    if len(az_zen) >= 2:
        a = np.array(az_zen)
        print(f"  -> spread among this cluster's pointings: "
              f"lon {np.ptp(a[:, 0]):.3f} deg, lat {np.ptp(a[:, 1]):.3f} deg "
              f"({'IDENTICAL geometry!' if np.ptp(a, axis=0).max() < 1e-3 else 'geometry differs'})")
    print()
