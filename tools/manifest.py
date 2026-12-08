"""Manifest of every indexing run: which design, corpus, GPUs and settings, and its result.

  sacct -X -n -P -S 2026-11-16 -u $USER -o JobID,JobName,State,Elapsed,SubmitLine \
      | python tools/manifest.py $PROJ/runs > results/runs.csv

Design labels (from the exact env of the submit line, so runs compare apple to apple):
  stock          unmodified graphrag, requests spread by tools/lb.py
  stock-vllmdp   unmodified graphrag behind vLLM's own data-parallel serving
  ours           EXTRACT_MODE=dist, CONTEXT_PROCS, REPORT_SCHEDULE=dist-ready,
                 REPORT_SEED_RETRY=1, REPORT_MAX_TOKENS=3000, REPORT_FIX_FLAG=1   (tag fix13)
  ours+sum       ours + SUMMARIZE_MODE=dist                                       (tag fix13sum)
  ours+sum-nosub ours+sum with REPORT_FIX_FLAG=0: no sub-community substitution, the same
                 work as stock graphrag (whose flag bug skips it)                 (tag fix13sumnf)
  ...+emb        any of the above with EMBED_MODE=dist (embedding workers)
  stock-variant  stock graphrag with a changed setting (chunk size, concurrency, caps...)
  ablation       anything else (intermediate steps; listed with their flags)

total_s = whole `graphrag index` command; pipeline_s = graphrag's pipeline only (see
pipeline_seconds). stages_s = sum of graphrag's per-workflow times (all runs have it).
Compare designs on stages_s when start-up noise matters.
"""
import csv, os, re, sys

FLAGS = ["EXTRACT_MODE", "CONTEXT_PROCS", "REPORT_SCHEDULE", "REPORT_SEED_RETRY",
         "REPORT_MAX_TOKENS", "REPORT_FIX_FLAG", "SUMMARIZE_MODE", "EMBED_MODE"]
VARIANT = ["CHUNK_SIZE", "CONCURRENCY", "MAX_TOKENS", "MAX_TOKENS_EXTRACT", "EXTRACT_CAP_RATIO",
           "STOCK_SAMPLING", "TEMPERATURE", "SEED", "KEEP_CACHE"]   # stock settings changed
OURS = {"EXTRACT_MODE": "dist", "REPORT_SCHEDULE": "dist-ready", "REPORT_SEED_RETRY": "1",
        "REPORT_MAX_TOKENS": "3000", "REPORT_FIX_FLAG": "1"}
root = sys.argv[1]


def stage_sum(out):
    """Sum of graphrag's own per-workflow times (stage_times.txt TOTAL): present for every
    run, measured identically for every design, excludes Python start-up."""
    f = os.path.join(out, "stage_times.txt")
    if os.path.exists(f):
        for line in open(f):
            if line.startswith("TOTAL"):
                return line.split()[1]
    return ""


def pipeline_seconds(out):
    """'Starting pipeline' -> 'Pipeline complete' in graphrag's own log (both designs log
    them the same way). Excludes Python start-up, which on the shared filesystem varies
    from ~20 s to over 200 s and is not part of either design."""
    log = os.path.join(out, "index.log")
    if not os.path.exists(log):
        return ""
    t0 = t1 = None
    for line in open(log, errors="replace"):
        if t0 is None and "Starting pipeline" in line:
            t0 = line[:8]
        elif "Pipeline complete" in line:
            t1 = line[:8]
    if not (t0 and t1 and t0[2] == ":" and t1[2] == ":"):
        return ""
    sec = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])  # noqa: E731
    d = sec(t1) - sec(t0)
    return d + 86400 if d < 0 else d                 # crossed midnight
w = csv.writer(sys.stdout)
w.writerow(["job", "name", "state", "elapsed", "corpus", "gpus", "design", "repeat", "tag",
            "flags", "total_s", "pipeline_s", "stages_s", "out_dir"])
for line in sys.stdin:
    p = line.rstrip("\n").split("|")
    if len(p) < 5 or "sbatch" not in p[4]:
        continue
    job, name, state, elapsed, sub = p[:5]
    if state.startswith("CANCELLED") and elapsed == "00:00:00":
        continue
    env = dict(re.findall(r"([A-Z_]+)=([^,\s]+)", sub.split("--export=", 1)[-1])) if "--export=" in sub else {}
    corpus, gpus, tag = env.get("RUN_NAME", "news100"), env.get("NGPU", "1"), env.get("TAG", "")
    flags = {k: env[k] for k in FLAGS + VARIANT if k in env}
    ours_flags = {k: v for k, v in flags.items() if k in FLAGS}
    variant = any(k in env for k in VARIANT if k != "KEEP_CACHE")
    if "stock_vllmdp" in sub:
        design, prefix = "stock-vllmdp", "vllmdp"
    elif "baseline_1gpu" in sub:
        design, prefix = "stock", "baseline"
    elif not ours_flags:
        design, prefix = ("stock-variant" if variant else "stock"), "stock"
    elif all(flags.get(k) == v for k, v in OURS.items()) and "CONTEXT_PROCS" in flags and not variant:
        design = "ours+sum" if flags.get("SUMMARIZE_MODE") == "dist" else "ours"
        prefix = "stock"
    elif (all(flags.get(k) == v for k, v in OURS.items() if k != "REPORT_FIX_FLAG")
          and flags.get("REPORT_FIX_FLAG") == "0" and flags.get("SUMMARIZE_MODE") == "dist"
          and "CONTEXT_PROCS" in flags and not variant):
        design, prefix = "ours+sum-nosub", "stock"
    else:
        design, prefix = "ablation", "stock"
    if flags.get("EMBED_MODE") == "dist" and design.startswith("ours"):
        design += "+emb"
    rep = re.search(r"r(\d+)$", tag)
    out = os.path.join(root, corpus, f"{prefix}-g{gpus}{'-' + tag if tag else ''}-job-{job}")
    tot, pipe, stages = "", pipeline_seconds(out), stage_sum(out)
    if os.path.exists(os.path.join(out, "total.txt")):
        tot = open(os.path.join(out, "total.txt")).read().strip().split("=")[-1]
    w.writerow([job, name, state.split()[0], elapsed, corpus, gpus, design, rep.group(1) if rep else "1",
                tag, ";".join(f"{k}={v}" for k, v in flags.items()), tot, pipe, stages,
                os.path.relpath(out, root) if os.path.isdir(out) else ""])
