"""vLLM server log -> CSV timeline (one row per 10 s stats line).

  python tools/vllm_timeline.py JOBDIR/vllm-chat*.log > timeline.csv
Columns: log,time,prompt_tps,gen_tps,running,waiting,kv_pct
"""
import re, sys

PAT = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*?prompt throughput: ([\d.]+).*?"
    r"generation throughput: ([\d.]+).*?Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"GPU KV cache usage: ([\d.]+)%")
print("log,time,prompt_tps,gen_tps,running,waiting,kv_pct")
for path in sys.argv[1:]:
    name = path.rsplit("/", 1)[-1]
    for line in open(path, errors="replace"):
        m = PAT.search(line)
        if m:
            print(name + "," + ",".join(m.groups()))
