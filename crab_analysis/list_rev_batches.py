"""
List which pointings fall into which batch of a revolution, exactly as
run_analysis.py splits them (same filters are NOT repeated: this reads
clusters.pickle directly, so zero-livetime clusters that run_analysis skips
may still appear here -- the batch boundaries can then differ by a cluster).

Usage:  python list_rev_batches.py 1019 8 [size=4]
"""
import sys, pickle
rev = sys.argv[1].zfill(4); bs = int(sys.argv[2]); size = int(sys.argv[3]) if len(sys.argv) > 3 else 4
with open('clusters.pickle', 'rb') as f:
    cl = pickle.load(f)
sel = [c for c in cl if len(c) == size and all(str(p)[:4] == rev for p, _ in c)]
print(f"{len(sel)} size-{size} clusters in revolution {rev}")
for b in range(0, len(sel), bs):
    grp = sel[b:b + bs]
    ids = [[str(p) for p, _ in c] for c in grp]
    nums = sorted(int(i[4:8]) for c in ids for i in c)
    print(f"\nbatch {b // bs}: {len(grp)} clusters, pointing numbers {nums[0]}..{nums[-1]}")
    for c in ids:
        print("   ", " ".join(c))
