import csv, glob, os, re, sys, collections
R = sys.argv[1]
def stages(d):
    f = os.path.join(d, "stage_times.txt")
    if not os.path.exists(f): return None
    out, info = {}, {}
    for line in open(f):
        m = re.match(r"(\w+)\s+([\d.]+)\s", line)
        if m: out[m.group(1)] = float(m.group(2))
        m = re.match(r"(\w+): ([\d,]+) rows", line)
        if m: info[m.group(1)] = int(m.group(2).replace(",", ""))
    return out, info
pats = ["news609/stock-g*-v2*", "news609/stock-g*-fix13sumnfe*", "legal/stock-g*-v2*", "legal/*fix13sumnf*",
        "ud4/stock-g*-v2*", "ud4/*fix13sumnfe*", "ud20/*"]
print("run extract finalize reports embed total | entities rels comms reports")
for p in pats:
    for d in sorted(glob.glob(os.path.join(R, p))):
        s = stages(d)
        if not s: print(os.path.relpath(d, R), "no stage_times"); continue
        st, inf = s
        g = lambda k: st.get(k, 0)
        print(f"{os.path.relpath(d,R):55s} {g('extract_graph'):7.0f} {g('finalize_graph'):5.0f} {g('create_community_reports'):6.0f} {g('generate_text_embeddings'):6.0f} {g('TOTAL'):7.0f} | {inf.get('entities')} {inf.get('relationships')} {inf.get('communities')} {inf.get('community_reports')}")
# detail for final News g8 runs
for d in sorted(glob.glob(os.path.join(R, "news609/stock-g8-fix13sumnfe*"))):
    print("==", os.path.basename(d))
    rr = list(csv.DictReader(open(os.path.join(d, "report_requests.csv"))))
    by = collections.defaultdict(list)
    for r in rr: by[r["community"]].append(r)
    first_fail = sum(1 for v in by.values() if any(x["attempt"] == "0" and x["ok"] == "False" for x in v))
    never = sum(1 for v in by.values() if not any(x["ok"] == "True" for x in v))
    gend = collections.defaultdict(float)
    for r in rr: gend[r["gpu"]] = max(gend[r["gpu"]], float(r["t_end"]))
    fails = [float(r["t_end"]) - float(r["t_start"]) for r in rr if r["ok"] == "False"]
    print(f" reports: communities {len(by)} first-attempt-fail {first_fail} never-ok {never}; gpu end {min(gend.values()):.0f}-{max(gend.values()):.0f}s; failed attempt median {sorted(fails)[len(fails)//2] if fails else 0:.0f}s")
    er = list(csv.DictReader(open(os.path.join(d, "extract_requests.csv"))))
    ge = collections.defaultdict(float); gc = collections.defaultdict(set)
    for r in er: ge[r["gpu"]] = max(ge[r["gpu"]], float(r["t_end"])); gc[r["gpu"]].add(r["chunk"])
    print(f" extract: gpu end {min(ge.values()):.0f}-{max(ge.values()):.0f}s; chunks/gpu {min(len(v) for v in gc.values())}-{max(len(v) for v in gc.values())}; length-capped {sum(r['finish_reason']=='length' for r in er)}/{len(er)}")
    sr = list(csv.DictReader(open(os.path.join(d, "summarize_requests.csv"))))
    t0 = min(float(r["t_start"]) for r in sr); t1 = max(float(r["t_end"]) for r in sr)
    print(f" summarize: {len(sr)} requests in {t1-t0:.0f}s = {len(sr)/(t1-t0):.0f}/s")
    em = list(csv.DictReader(open(os.path.join(d, "embed_requests.csv"))))
    print(f" embed blocks {len(em)}")
