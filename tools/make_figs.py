"""Paper figures from the committed results.  python tools/make_figs.py OUTDIR

  scaling.pdf    total time vs. GPUs (stock vs. ours) + per-stage bars at 8 GPUs
  occupancy.pdf  requests running on all chat GPUs over one 8-GPU run (stock vs. ours)
"""
import csv, os, sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
STOCK, OURS, INK, MUTED, GRID = "#6b6b6b", "#1f5fa8", "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42})

# runs per GPU count (news609); a list holds repeats (mean plotted, range as an error bar)
N = "news609/"
RUNS = {"stock": {1: [N + "stock-g1-v2-job-20594658"], 2: [N + "stock-g2-v2-job-20594657"],
                  4: [N + "stock-g4-v2-job-20594656"],
                  8: [N + "stock-g8-v2-job-20610680", N + "stock-g8-v2r2-job-20753754",
                      N + "stock-g8-v2r3-job-20753756"],
                  16: [N + "stock-g16-v2-job-20753752"]},
        "ours": {1: [N + "stock-g1-fix13sumnfe-job-20790131"], 2: [N + "stock-g2-fix13sumnfe-job-20790132"],
                 4: [N + "stock-g4-fix13sumnfe-job-20790133"],
                 8: [N + "stock-g8-fix13sumnfe-job-20790134", N + "stock-g8-fix13sumnfer2-job-20790135",
                     N + "stock-g8-fix13sumnfer3-job-20790136"],
                 16: [N + "stock-g16-fix13sumnfe-job-20790137"]}}


def stages(d):
    """{stage: seconds} from stage_times.txt (graphrag's own per-workflow times)."""
    out = {}
    for line in open(os.path.join(R, d, "stage_times.txt")):
        p = line.split()
        if len(p) >= 2 and p[0] not in ("stage", "TOTAL") and p[1].replace(".", "").isdigit():
            out[p[0]] = float(p[1])
    return out


def total(d):
    """sum of graphrag's per-workflow times (excludes python start-up), as in the paper"""
    return sum(stages(d).values())


def mean(xs):
    return sum(xs) / len(xs)


def scaling():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    for key, col, mk, lab in (("stock", STOCK, "s", "Stock"), ("ours", OURS, "o", "Ours")):
        g = sorted(RUNS[key]); runs = [[total(d) / 3600 for d in RUNS[key][x]] for x in g]
        t = [mean(r) for r in runs]
        a.plot(g, t, color=col, marker=mk, ms=4, lw=1.4, label=lab, zorder=3)
        a.errorbar(g, t, yerr=[[m - min(r) for m, r in zip(t, runs)], [max(r) - m for m, r in zip(t, runs)]],
                   fmt="none", ecolor=col, elinewidth=0.8, capsize=1.5, zorder=3)
        a.plot(g, [t[0] / x for x in g], color=col, lw=0.7, ls=(0, (2, 2)), zorder=2)  # linear scaling
        a.annotate(lab, (g[-1], t[-1]), xytext=(4, 0), textcoords="offset points",
                   va="center", color=INK, fontsize=7)
    a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16]); a.set_xticklabels(["1", "2", "4", "8", "16"])
    a.set_xlim(0.8, 30); a.set_ylim(0, 4.5)
    a.set_xlabel("GPUs"); a.set_ylabel("Indexing time (h)")
    a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
    a.text(2.3, 4.05, "dashed: linear scaling", color=MUTED, fontsize=6)
    a.set_title("(a) Total time, 609 articles", fontsize=7.5, color=INK, loc="left")

    # (b) stage breakdown at 8 GPUs, stacked horizontal bars
    parts = [("Extraction", ["extract_graph"]), ("Reports", ["create_community_reports"]),
             ("Embeddings", ["generate_text_embeddings"])]
    shades = ["#9cb9dc", "#1f5fa8", "#d0d0d0"]
    for y, key in ((1, "stock"), (0, "ours")):
        sts = [stages(d) for d in RUNS[key][8]]; left = 0
        for (name, ks), c in zip(parts, shades):
            w = mean([sum(st.get(k, 0) for k in ks) for st in sts]) / 3600
            b.barh(y, w, left=left, color=c, height=0.55, edgecolor="white", lw=1)
            left += w
        b.text(left + 0.04, y, f"{mean([total(d) for d in RUNS[key][8]]) / 3600:.2f} h", va="center", fontsize=6.5, color=INK)
    b.set_yticks([1, 0]); b.set_yticklabels(["Stock", "Ours"]); b.tick_params(axis="y", length=0)
    b.set_xlim(0, 2.75); b.set_xlabel("Time at 8 GPUs (h)")
    b.xaxis.grid(True, color=GRID, lw=0.5); b.set_axisbelow(True)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=c, label=n) for (n, _), c in zip(parts, shades)], ncol=3,
             loc="upper center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=5.5,
             handlelength=0.9, handleheight=0.9, columnspacing=0.7, handletextpad=0.3, borderaxespad=0)
    b.set_ylim(-0.5, 1.85)
    b.set_title("(b) Stages, 8 GPUs", fontsize=7.5, color=INK, loc="left", pad=10)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "scaling.pdf")); plt.close(fig)


def running_series(d):
    """(t, total running) in 10-s bins, t=0 at the start of `graphrag index`."""
    bins = defaultdict(int); t_first = None
    rows = list(csv.DictReader(open(os.path.join(R, d, "vllm_timeline.csv"))))
    ts = [datetime.strptime("2026-" + r["time"], "%Y-%m-%d %H:%M:%S").timestamp() for r in rows]
    for r, t in zip(rows, ts):
        if int(r["running"]) > 0 and t_first is None:
            t_first = t
    st = stages(d)
    pre = st.get("load_input_documents", 0) + st.get("create_base_text_units", 0) + st.get("create_final_documents", 0)
    t0 = t_first - pre                              # first request = start of extract_graph
    for r, t in zip(rows, ts):
        bins[int((t - t0) // 10)] += int(r["running"])
    k = sorted(bins)
    return [x * 10 for x in k], [bins[x] for x in k], st, pre


def occupancy():
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.3), sharex=True)
    for ax, key, col, lab in ((axes[0], "stock", STOCK, "Stock GraphRAG"), (axes[1], "ours", OURS, "Ours")):
        t, n, st, pre = running_series(RUNS[key][8][0])
        ax.fill_between(t, n, step="post", color=col, alpha=0.25, lw=0)
        ax.step(t, n, where="post", color=col, lw=0.8)
        ax.axhline(512, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        # stage spans from graphrag's own workflow times
        e0 = pre; e1 = e0 + st["extract_graph"]
        r0 = e1 + sum(st.get(k, 0) for k in ("finalize_graph", "extract_covariates", "create_communities",
                                              "create_final_text_units"))
        r1 = r0 + st["create_community_reports"]; m1 = r1 + st["generate_text_embeddings"]
        names = ("extraction", "reports", "embed.") if key == "stock" else ("extr.", "rep.", "")
        for (x0, x1), name in zip(((e0, e1), (r0, r1), (r1, m1)), names):
            ax.axvline(x1, color=MUTED, lw=0.5)
            ax.text((x0 + x1) / 2, 560, name, ha="center", fontsize=6, color=MUTED)
        ax.set_ylim(0, 640); ax.set_yticks([0, 256, 512])
        ax.text(0.99, 0.62, lab, transform=ax.transAxes, ha="right", fontsize=7, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    axes[1].set_xlabel("Time since start of indexing (s)")
    fig.text(0.01, 0.55, "Requests running on 8 GPUs", rotation=90, va="center", fontsize=7, color=INK)
    axes[1].set_xlim(0, 7800)
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0.03, 0, 1, 1))
    fig.savefig(os.path.join(OUT, "occupancy.pdf")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scaling(); occupancy()
    print("wrote", os.path.join(OUT, "scaling.pdf"), os.path.join(OUT, "occupancy.pdf"))
