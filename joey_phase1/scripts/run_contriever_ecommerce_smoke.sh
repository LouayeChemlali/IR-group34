#!/bin/bash
#SBATCH --job-name=contriever_ecommerce_smoke
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/logs/contriever_ecommerce_smoke_%j.out
#SBATCH --error=/vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/logs/contriever_ecommerce_smoke_%j.err

set -euo pipefail

# Navigate to the official TRQA repository
cd /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/code/ecommerce_run

# Activate the Python environment
source /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/.venv/bin/activate

# Configure Hugging Face cache
export HF_HOME=/vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/data/huggingface_cache
export OPENAI_API_KEY=unused-for-contriever
export OMP_NUM_THREADS=4

echo "=== Running on node ==="
hostname

echo "=== GPU information ==="
nvidia-smi

echo "=== Verify PyTorch GPU access ==="
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'GPU not available'"

echo "=== Starting Contriever retrieval ==="

python ../total-recall-qa/c5_task_evaluation/run_evalution.py \
  --pipeline retrieval \
  --dataset synthetic_ecommerce \
  --subset test \
  --dataset_file /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/code/total-recall-qa/dataset/TRQA/E-Commerce/test/queries_ecommerce_test.jsonl \
  --qrel_file /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/code/total-recall-qa/dataset/TRQA/E-Commerce/test/trec_qrels_ecommerce_test.txt \
  --retriever contriever \
  --index_dir corpus_datasets/corpus \
  --corpus_path /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/data/ecommerce/corpus_ecommerce_rewritten.jsonl \
  --retrieval_eval_ks 3 10 100 1000 \
  --limit 1 \
  --run smoke_ecommerce \
  --output_dir /vol/csedu-nobackup/course/I00041_informationretrieval/users/joeyparauti/results/smoke_ecommerce

echo "=== Smoke test completed successfully ==="
