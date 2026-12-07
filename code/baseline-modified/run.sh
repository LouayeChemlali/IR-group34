#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --constraint=xeon
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --job-name=contriever
#SBATCH --output=logs/baseline_%j.log
set -euo pipefail
cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/men
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$CUDA_CACHE_PATH" "$TMPDIR"

export ATEN_CPU_CAPABILITY=default FAISS_OPT_LEVEL=generic
export ONEDNN_MAX_CPU_ISA=SSE41 DNNL_MAX_CPU_ISA=SSE41
export MKL_ENABLE_INSTRUCTIONS=SSE4_2
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

.venv/bin/python -u code/baseline-modified/retrieve.py "$@"
