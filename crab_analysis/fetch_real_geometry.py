import sys, os, pickle, hashlib, ftplib, tempfile, collections
import numpy as np

sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info
from pyspi.utils.function_utils import find_needed_ids
from pyspi.io.package_data import get_path_of_external_data_dir
import astropy.io.fits as fits



FORCE_ALL = "--force-all" in sys.argv
DRY = "--dry-run" in sys.argv
HOST = "isdcarc.unige.ch"
EXT = get_path_of_external_data_dir()
FNAME = "sc_orbit_param.fits.gz"


with open("clusters.pickle", "rb") as f:
    clusters = pickle.load(f)
needed = collections.OrderedDict()  
for cl in clusters:
    for p_id, path in cl:
        try:
            ts, _, _, _ = extract_pointing_info(path, p_id)
            needed[find_needed_ids(ts)] = str(p_id)
        except Exception as e:
            print(f"  could not resolve {p_id}: {e}")
print(f"\n{len(needed)} distinct pointing ids needed; external data dir: {EXT}")




def gfile(pid):
    return os.path.join(EXT, "pointing_data", pid, FNAME)




def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()



sums = {}
for pid in needed:
    p = gfile(pid)
    if os.path.exists(p):
        sums[pid] = md5(p)
count = collections.Counter(sums.values())
suspicious = [pid for pid in needed
              if pid not in sums or count[sums[pid]] > 1 or FORCE_ALL]
print(f"existing files: {len(sums)}, distinct checksums: {len(count)}")
print(f"to download: {len(suspicious)}")
if not suspicious:
    print("Nothing to do")
    sys.exit(0)




try:
    ftp = ftplib.FTP(HOST, timeout=30)
    ftp.login()
    ftp.set_pasv(True)
    print(f"connected to ftp://{HOST}")
except Exception as e:
    print(f"\n!!! cannot reach ftp://{HOST}: {type(e).__name__}: {e}")
    with open("needed_geometry_ids.txt", "w") as f:
        for pid in suspicious:
            f.write(f"{pid}\t/arc/rev_3/scw/{pid[:4]}/{pid}.001/{FNAME}\n")
    sys.exit(2)

if DRY:
    print("--dry-run: stopping before any download.")
    sys.exit(0)





ok, failed = 0, []
for i, pid in enumerate(suspicious, 1):
    remote = f"/arc/rev_3/scw/{pid[:4]}/{pid}.001/{FNAME}"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".fits.gz") as tmp:
            ftp.retrbinary(f"RETR {remote}", tmp.write)
            tmp_path = tmp.name
        with fits.open(tmp_path) as hd:
            n = len(hd['INTL-ORBI-SCP'].data)
        if n < 11:
            raise ValueError(f"only {n} orbit rows (need >= 11)")
        os.makedirs(os.path.dirname(gfile(pid)), exist_ok=True)
        if os.path.lexists(gfile(pid)):
            os.remove(gfile(pid))
        os.replace(tmp_path, gfile(pid))
        ok += 1
        if i % 10 == 0 or i == len(suspicious):
            print(f"  {i}/{len(suspicious)} done")
    except Exception as e:
        failed.append((pid, f"{type(e).__name__}: {e}"))
        try:
            ftp = ftplib.FTP(HOST, timeout=30); ftp.login(); ftp.set_pasv(True)
        except Exception:
            pass

        

print(f"\ndownloaded and verified: {ok}; failed: {len(failed)}")
for pid, msg in failed[:20]:
    print(f"   {pid}: {msg}")

sums2 = {pid: md5(gfile(pid)) for pid in needed if os.path.exists(gfile(pid))}
c2 = collections.Counter(sums2.values())
print(f"after fix: {len(sums2)} files, {len(c2)} distinct checksums")

