import sys
import yaml
import numpy as np


sys.path.insert(0, '.')
from MultinestClusterFit import extract_pointing_info



CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
REVOLUTION = sys.argv[2] if len(sys.argv) > 2 else "0727"
POINTING_ID = sys.argv[3] if len(sys.argv) > 3 else "072700020010"



with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)
base_dir = config['data']['base_dir']
pointing_path = f"{base_dir}/{REVOLUTION}"



print(f"Raw brightness-per-bin check:")
print(f"Reading pointing {POINTING_ID} from {pointing_path}\n")



time_start, time_elapsed, energy_bins, counts = extract_pointing_info(
    pointing_path, POINTING_ID
)

#sum over all 19 detectors -> one spectrum, time_elapsed is per-detector livetime (seconds)
counts_summed = counts.sum(axis=0)         
livetime = float(np.mean(time_elapsed))   #seconds
bin_widths = np.diff(energy_bins)     #keV




print(f"Livetime (mean over detectors): {livetime:.1f} s")
print(f"Native bins: {len(counts_summed)}  "
      f"(from {energy_bins[0]:.1f} to {energy_bins[-1]:.1f} keV)\n")



print(f"{'E_min':>8} {'E_max':>8} {'counts':>10} {'rate [cts/s]':>14} "
      f"{'brightness [cts/s/keV]':>24}")
for i in range(len(counts_summed)):
    rate = counts_summed[i] / livetime
    brightness = rate / bin_widths[i]
    print(f"{energy_bins[i]:8.1f} {energy_bins[i+1]:8.1f} "
          f"{counts_summed[i]:10.0f} {rate:14.5f} {brightness:24.6f}")

E_LO, E_HI = config['energyrange']['default']



print(f"\nChecking invariance under different bin groupings")

def total_in_range(edges, counts_per_bin, e_lo, e_hi):
    total = 0.0
    for i in range(len(counts_per_bin)):
        b_lo, b_hi = edges[i], edges[i + 1]
        if b_hi > e_lo and b_lo < e_hi:
            total += counts_per_bin[i]
    return total



def merge_bins(edges, counts_per_bin, group_size):
    n = len(counts_per_bin)
    n_groups = n // group_size
    merged_counts = np.zeros(n_groups)
    merged_edges = [edges[0]]
    for g in range(n_groups):
        lo = g * group_size
        hi = lo + group_size
        merged_counts[g] = counts_per_bin[lo:hi].sum()
        merged_edges.append(edges[hi])
    leftover = n - n_groups * group_size
    if leftover:
        print(f"(note: {leftover} trailing native bins left ungrouped "
        f"and excluded from this merged spectrum)")
    return np.array(merged_edges), merged_counts



native_total = total_in_range(energy_bins, counts_summed, E_LO, E_HI)
print(f"\n  native binning ({len(counts_summed)} bins): "
      f"total counts in range = {native_total:.0f}, "
      f"rate = {native_total/livetime:.5f} cts/s")



for group_size in (2, 4):
    merged_edges, merged_counts = merge_bins(energy_bins, counts_summed, group_size)
    merged_total = total_in_range(merged_edges, merged_counts, E_LO, E_HI)
    print(f"  merged x{group_size} ({len(merged_counts)} bins): "
          f"total counts in range = {merged_total:.0f}, "
          f"rate = {merged_total/livetime:.5f} cts/s")
