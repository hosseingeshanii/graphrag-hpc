#!/bin/bash
#SBATCH -J chk-levelctx
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
cd /scratch/user/$USER/graphrag-hpc/code
source env/env.sh >/dev/null 2>&1
CONTEXT_PROCS=12 REPORT_FIX_FLAG=1 $GRAG_ENV/bin/python tools/check_level_context.py /scratch/user/$USER/graphrag-hpc/runs/news609/stock-g8-fix13-job-20744232
