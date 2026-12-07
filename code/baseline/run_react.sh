#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --constraint=xeon
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --job-name=react
#SBATCH --output=logs/react_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export FAISS_OPT_LEVEL=generic TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1

.venv/bin/python -u code/baseline/react.py "$@"
