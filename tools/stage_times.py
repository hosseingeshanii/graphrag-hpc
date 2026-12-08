"""Print time per indexing stage from graphrag's stats.json, plus graph size.
usage: python tools/stage_times.py <job-output-dir>
"""
import json, os, sys, glob
d = sys.argv[1]
stats = glob.glob(os.path.join(d, "output", "**", "stats.json"), recursive=True)
if not stats:
    sys.exit("no stats.json found")
s = json.load(open(stats[0]))
wf = s.get("workflows", {})
tot = s.get("total_runtime") or sum(v.get("overall", 0) for v in wf.values())
print(f"{'stage':40s} {'seconds':>10s} {'share':>7s}")
for k, v in wf.items():
    t = v.get("overall", 0)
    print(f"{k:40s} {t:10.1f} {100*t/tot:6.1f}%")
print(f"{'TOTAL':40s} {tot:10.1f}")
try:
    import pandas as pd
    for name in ("entities", "relationships", "communities", "community_reports", "text_units"):
        p = glob.glob(os.path.join(d, "output", "**", f"{name}.parquet"), recursive=True)
        if p:
            print(f"{name}: {len(pd.read_parquet(p[0])):,} rows")
except ImportError:
    pass
