#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --constraint=xeon
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --job-name=react-modified
#SBATCH --output=logs/modified_%j.log
set -euo pipefail
cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/men
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$CUDA_CACHE_PATH" "$TMPDIR"

export FAISS_OPT_LEVEL=generic TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1

.venv/bin/python -u code/baseline-modified/react.py "$@"
