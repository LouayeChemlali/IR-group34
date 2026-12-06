# Phase 1.1 - Contriever Retrieval (Joey)

## Implementation

This reproduction uses the original TRQA evaluation code,
rather than a custom retrieval implementation.

The upstream commit is recorded in upstream_commit.txt.
Installed Python dependencies are recorded in requirements.lock.

## Experimental setup

- Retriever: Contriever
- Datasets: TRQA-Wiki1 and TRQA-Ecommerce
- Split: test
- Wiki1: partial Wikipedia corpus, 169 queries
- Ecommerce: 900 queries
- Evaluation: Entity Recall@3, @10, @100 and @1000
- Hardware: NVIDIA RTX 2080 Ti
- Python: 3.10
- PyTorch: 2.6.0+cu124

## Execution

The scripts directory contains the original Slurm scripts
used for the smoke tests and full evaluations.

The scripts require the TRQA repository, corpora, FAISS
indices and Python environment to be available locally.

Absolute paths must be adapted to the user's cluster workspace.
The corpus_datasets/corpus directory must point to the
appropriate Contriever index directory for each dataset.

OPENAI_API_KEY is a dummy placeholder required during import.
No OpenAI API calls are needed for retrieval.

## Results

The results directory contains the evaluation metrics
for both complete test sets.

Slurm jobs:
- Wiki1: 12627057
- Ecommerce: 12627098

Both jobs completed successfully with exit code 0:0.

The full TREC run files, corpora, indices and model weights
are retained on the cluster and are not included here.

The final smoke-test message in the full scripts is a
leftover log message, not a restriction on evaluation size.
