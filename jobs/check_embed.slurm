#!/bin/bash
#SBATCH -J chk-embed
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
source env/env.sh >/dev/null 2>&1
SRC=${SRC:-$PROJ/runs/news100/stock-g2-fix13sum-job-20757610}
$GRAG_ENV/bin/python tools/check_embed.py "$SRC" "$PROJ/runs/embedcheck/job-$SLURM_JOB_ID"
