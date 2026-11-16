"""
Which SPI response version (and how many live detectors) each revolution uses.
Reads only the first and last pointing of every revolution; no fit is run.

Usage:  python rev_response_versions.py config.yaml
        python rev_response_versions.py config.yaml 0422 1019 1667   (selected revolutions)
"""
import sys, os, io, contextlib
import yaml
from astropy.table import Table
sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_response_version
from pyspi.utils.livedets import get_live_dets

DEFAULT = ['0422', '0727', '1019', '1327', '1593', '1597', '1598', '1599',
           '1644', '1658', '1661', '1662', '1664', '1667']
cfg = yaml.safe_load(open(sys.argv[1]))
def _find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        for v in o.values():
            r = _find(v, k)
            if r is not None: return r
base = _find(cfg, 'base_dir') or '.'
revs = [r.zfill(4) for r in sys.argv[2:]] or DEFAULT

print(f"{'rev':>5} {'first pointing time':>20} {'resp.ver':>8} {'live dets':>9} | "
      f"{'last pointing time':>20} {'resp.ver':>8} {'live dets':>9}")
for rev in revs:
    path = os.path.join(base, rev)
    try:
        t = Table.read(os.path.join(path, 'pointing.fits'))
        ptids = []
        for r in t:
            p = str(r['PTID_ISOC'])
            if p[:4] == rev and p not in ptids:
                ptids.append(p)
        out = []
        for p in (ptids[0], ptids[-1]):
            with contextlib.redirect_stdout(io.StringIO()):
                ts, lt, eb, cnt = extract_pointing_info(path, p)
            out.append((ts, find_response_version(ts),
                        len(get_live_dets(time=ts, event_types=["single"]))))
        (a, va, na), (b, vb, nb) = out
        print(f"{rev:>5} {a:>20} {va:>8} {na:>9} | {b:>20} {vb:>8} {nb:>9}")
    except Exception as e:
        print(f"{rev:>5} skipped ({type(e).__name__}: {e})")
