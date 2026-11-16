import sys, os, pickle

sys.path.insert(0, '.')
import yaml
from collections import Counter
from PointingClusters import PointingClusters



cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"))
if os.path.exists("clusters.pickle"):
    os.replace("clusters.pickle", "clusters_old.pickle")
    print("moved existing clusters.pickle -> clusters_old.pickle")
pc = PointingClusters(
    orbit_paths=[cfg['data']['base_dir']],
    min_angle_dif=0.5, max_angle_dif=15.0, max_time_dif=0.5,
    radius_around_source=8.0, min_time_elapsed=300.0,
    cluster_size_range=(2, 4),
    center_ra=cfg['rightascension']['default'],
    center_dec=cfg['declination']['default'],
)

with open("clusters.pickle", "wb") as f:
    pickle.dump(pc.pointings, f)
print(f"\nSaved {len(pc.pointings)} clusters to clusters.pickle")
print("clusters per revolution:", dict(Counter(str(c[0][0])[:4] for c in pc.pointings)))
print("cluster sizes:", dict(Counter(len(c) for c in pc.pointings)))
