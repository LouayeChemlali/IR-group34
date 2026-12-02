#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --job-name=p11-contriever
#SBATCH --output=logs/p11_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export ATEN_CPU_CAPABILITY=default ONEDNN_MAX_CPU_ISA=SSE41 DNNL_MAX_CPU_ISA=SSE41
export MKL_ENABLE_INSTRUCTIONS=SSE4_2 FAISS_OPT_LEVEL=generic
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -u code/reproduce.py "${1:?wiki1 or ecommerce}" --split "${2:-test}" --limit "${3:-0}"

