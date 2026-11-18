import argparse
import gc
import importlib.metadata
import json
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT.parent.parent / "shared/trqa/data"
REFERENCE = PROJECT / "code/total-recall-qa/dataset/TRQA"
MODEL = PROJECT / "models/contriever-msmarco"
CUTOFFS = [3, 10, 100, 1000]
BATCH_SIZE = 32
MAX_LENGTH = 64


def entity_id(passage_id):
    return passage_id.rsplit("-", 1)[0]


def recall_at_k(ranked_passages, relevant_entities, k):
    retrieved_entities = {entity_id(pid) for pid in ranked_passages[:k]}
    return len(retrieved_entities & relevant_entities) / len(relevant_entities)


def load_encoder(threads):
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.base.modules import Transformer
    from sentence_transformers.sentence_transformer.modules import Pooling

    torch.set_num_threads(threads)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(42)
    transformer = Transformer(
        str(MODEL),
        model_kwargs={"local_files_only": True, "attn_implementation": "eager"},
        processor_kwargs={"local_files_only": True, "model_max_length": MAX_LENGTH},
        unpad_inputs=False,
    )
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="mean")
    model = SentenceTransformer(modules=[transformer, pooling], device="cpu")
    return model


def encode_questions(questions, threads):
    return load_encoder(threads).encode(
        [q["question"] for q in questions], batch_size=BATCH_SIZE,
        normalize_embeddings=True, show_progress_bar=False,
        convert_to_numpy=True, precision="float32",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["wiki1", "ecommerce"])
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 = all questions")
    args = parser.parse_args()

    collection = "Wiki1" if args.dataset == "wiki1" else "E-Commerce"
    tag = "val" if args.split == "validation" else "test"
    folder = REFERENCE / collection / args.split
    query_file = folder / f"queries_{args.dataset}_{tag}.jsonl"
    qrel_file = folder / f"trec_qrels_{args.dataset}_{tag}.txt"
    with query_file.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        questions = questions[:args.limit]
    gold = {}
    with qrel_file.open(encoding="utf-8") as f:
        for line in f:
            qid, _, passage, relevance = line.split()
            if int(relevance) > 0:
                gold.setdefault(qid, set()).add(entity_id(passage))

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    vectors = encode_questions(questions, threads)
    gc.collect()

    import faiss
    faiss.omp_set_num_threads(threads)
    if args.dataset == "wiki1":
        corpus = DATA / "shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
        index_file = PROJECT / "indices/indices/wiki_partial/contriever_partial/contriever_Flat.index"
    else:
        corpus = DATA / "ecommerce/corpus_ecommerce_rewritten.jsonl"
        index_file = PROJECT / "indices/indices/ecommerce/contriever/contriever_Flat.index"
    index = faiss.read_index(str(index_file))
    with corpus.open(encoding="utf-8") as f:
        passage_ids = [str(json.loads(line)["id"]) for line in f]

    run_id = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = PROJECT / "results/baseline" / f"{args.dataset}_{args.split}_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "run.trec").open("w", encoding="utf-8") as run:
        for start in range(0, len(questions), BATCH_SIZE):
            scores, positions = index.search(vectors[start:start + BATCH_SIZE], max(CUTOFFS))
            for question, query_scores, query_positions in zip(
                questions[start:start + BATCH_SIZE], scores, positions
            ):
                retrieved = [passage_ids[int(pos)] for pos in query_positions]
                qid = question["id"]
                row = {"query_id": qid}
                for k in CUTOFFS:
                    row[f"entity_recall@{k}"] = recall_at_k(retrieved, gold[qid], k)
                rows.append(row)
                for rank, (pid, score) in enumerate(zip(retrieved, query_scores), 1):
                    run.write(f"{qid} Q0 {pid} {rank} {float(score):.9g} contriever\n")

    metrics = {}
    for k in CUTOFFS:
        key = f"entity_recall@{k}"
        metrics[key] = 100 * sum(row[key] for row in rows) / len(rows)
    summary = {
        "dataset": args.dataset, "split": args.split, "num_queries": len(rows),
        "metrics_percent": metrics,
        "parameters": {"model": str(MODEL), "query_max_length": MAX_LENGTH,
                       "batch_size": BATCH_SIZE, "top_k": max(CUTOFFS),
                       "precision": "float32", "device": "cpu", "seed": 42},
        "inputs": {"queries": str(query_file), "qrels": str(qrel_file),
                   "index": str(index_file), "corpus": str(corpus)},
        "packages": {name: importlib.metadata.version(name)
                     for name in ["torch", "transformers", "sentence-transformers", "numpy", "faiss-cpu"]},
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "per_query.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
