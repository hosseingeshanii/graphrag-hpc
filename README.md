# GraphRAG at Supercomputer Scale

Parallel GraphRAG indexing on GPU clusters: code and result summaries.

The code runs Microsoft GraphRAG 3.3 on a Slurm cluster with one vLLM server per GPU and
replaces five GraphRAG functions at run time with versions that change only how requests
are sent:

- a single report pool that holds the communities of all levels, sorted largest first,
  in place of the barrier between report levels,
- one pull-based worker process per GPU for extraction, description summarization and
  reports, plus a pool of embedding workers,
- retries of failed reports with a new seed (42 + attempt).

GraphRAG's prompts, parsers, settings and outputs are unchanged.

## Layout

| Path | Contents |
|---|---|
| `tools/graphrag_hpc.py` | Runs GraphRAG's own CLI with the replacements applied. Options are set by environment variables (see the file header). |
| `tools/dist_extract.py` | Per-GPU workers for graph extraction (both turns of a chunk go to the same GPU). |
| `tools/dist_summarize.py` | Per-GPU workers for description summarization. |
| `tools/dist_reports.py` | Report pool, per-GPU report workers, seed-varied retries, parallel report-input construction. |
| `tools/dist_embed.py` | Embedding workers; vectors are written in the original row order. |
| `tools/lb.py` | Least-outstanding-requests HTTP load balancer used for the stock GraphRAG baseline. |
| `tools/make_config.py` | Writes GraphRAG's `settings.yaml` for the local vLLM servers. |
| `tools/check_*.py`, `tools/checks/` | Checks that the replacements produce the same outputs as stock GraphRAG. |
| `tools/stage_times.py`, `vllm_timeline.py`, `manifest.py`, `analyze_final.py` | Per-stage times, vLLM batch timelines, run table, run statistics. |
| `tools/make_figs.py` | Scaling and GPU-occupancy figures from `results/`. |
| `jobs/stock_ngpu.slurm` | Main job: starts N chat vLLM servers and one embedding server, then runs stock GraphRAG or the proposed design. |
| `jobs/node_servers.sh` | Starts the vLLM servers on one node. |
| `env/` | Environment setup (two conda environments on `/scratch`) and paths. |
| `scripts/` | Model download and corpus preparation. |
| `results/` | Per-stage times of every run (`stage_times.txt`), the run table (`runs.csv`), and the vLLM timelines used for the occupancy figure. |

## Running on Grace (TAMU HPRC)

```bash
cd /scratch/user/$USER/graphrag-hpc/code
bash env/setup_env.sh                 # once
bash scripts/download_models.sh       # once: Qwen2.5-7B-Instruct and BGE-M3
source env/env.sh

# corpora
$GRAG_ENV/bin/python scripts/prepare_data.py --root $PROJ/runs/news609          # News (609 articles)
$GRAG_ENV/bin/python scripts/prepare_ultradomain.py --root $PROJ/runs/legal --domain legal
# UD4 / UD20: run prepare_ultradomain.py once per domain with the same --root

# stock GraphRAG on 8 GPUs (8 chat GPUs + 1 embedding GPU = 5 nodes)
sbatch -A <account> -N 5 --export=ALL,NGPU=8,RUN_NAME=news609 jobs/stock_ngpu.slurm

# proposed design on 8 GPUs
sbatch -A <account> -N 5 --export=ALL,NGPU=8,RUN_NAME=news609,TAG=ours,\
EXTRACT_MODE=dist,SUMMARIZE_MODE=dist,EMBED_MODE=dist,EMBED_WORKERS=8,\
REPORT_SCHEDULE=dist-ready,REPORT_FIX_FLAG=0,REPORT_SEED_RETRY=1,REPORT_MAX_TOKENS=3000,\
CONTEXT_PROCS=16 jobs/stock_ngpu.slurm
```

A run with N chat GPUs needs ceil((N+1)/2) nodes. Use `EMBED_WORKERS=16` at 16 GPUs.
Each run writes to `$PROJ/runs/<RUN_NAME>/stock-g<N>[-<TAG>]-job-<id>/`.

## Figures

```bash
python tools/make_figs.py <outdir>     # writes scaling.pdf and occupancy.pdf
```

In `results/`, runs tagged `v2` are stock GraphRAG and runs tagged `fix13sumnfe` are the
proposed design.
