"""Print every column of the pointing.fits row for one pointing, plus the
orbit-file columns PySPI needs. Usage:
    python inspect_pointing_columns.py [data_dir=0422] [ptid8=04220002]
"""
import sys, os, yaml
import numpy as np
from astropy.table import Table
cfg = yaml.safe_load(open('config.yaml'))
def _find(o, key):
    if isinstance(o, dict):
        if key in o: return o[key]
        for v in o.values():
            r = _find(v, key)
            if r is not None: return r
    return None
base = _find(cfg, 'base_dir') or '.'
print('base_dir:', base)
d = sys.argv[1] if len(sys.argv) > 1 else '0422'
pt = sys.argv[2] if len(sys.argv) > 2 else '04220002'
t = Table.read(os.path.join(base, d, 'pointing.fits'))
print("columns:", t.colnames)
i = np.argwhere(t['PTID_ISOC'] == pt)[-1][0]
for c in t.colnames:
    print(f"  {c:20s} {t[c][i]}")
print("\nPySPI needs RA_SCX, DEC_SCX, RA_SCZ, DEC_SCZ (+ SPI misalignment matrix).")
