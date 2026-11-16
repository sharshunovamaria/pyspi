"""
Standalone: reruns ONLY the clustering step (no MultiNest fit) to print
the real-vs-substituted geometry breakdown, since that print happens
inside PointingClusters() itself and gets skipped if clusters.pickle
already exists. Uses the exact same parameters as run_analysis.py.
"""
import sys
sys.path.insert(0, '.')
import yaml
from PointingClusters import PointingClusters

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

print("=== Re-running clustering only (no fit) to get the geometry breakdown ===")
pc = PointingClusters(
    orbit_paths=[config['data']['base_dir']],
    min_angle_dif=0.5,
    max_angle_dif=15.0,
    max_time_dif=0.5,
    radius_around_source=8.0,
    min_time_elapsed=300.0,
    cluster_size_range=(2, 4),
    center_ra=config['rightascension']['default'],
    center_dec=config['declination']['default'],
)
print(f"\nDone. {len(pc.pointings)} clusters found (this does NOT overwrite your existing clusters.pickle).")
