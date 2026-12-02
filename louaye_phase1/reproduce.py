import argparse
import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = Path(__file__).resolve().parents[1]
SHARED = BASE.parent.parent / "shared/trqa/data"
MODEL = BASE / "models/contriever-msmarco"
KS = [3, 10, 100, 1000]
BATCH = 32

DATASETS = {
    "wiki1": {
        "dir": "Wiki1",
        "corpus": SHARED / "shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl",
        "index": BASE.parent / "men/indices/indices/wiki_partial/contriever_partial/contriever_Flat.index",
        "paper": [3.50, 9.93, 39.70, 71.63],
    },
    "ecommerce": {
        "dir": "E-Commerce",
        "corpus": SHARED / "ecommerce/corpus_ecommerce_rewritten.jsonl",
        "index": BASE / "indices/hf/indices/ecommerce/contriever/contriever_Flat.index",
        "paper": [1.80, 4.46, 21.09, 61.62],
    },
}


def entity_id(pid):
    return pid.rsplit("-", 1)[0]


def doc_text(doc, dataset):
    if "title" not in doc:
        return doc["contents"]
    if dataset == "ecommerce":
        return '"' + doc["title"] + '"\n' + doc["contents"]
    return doc["title"] + "\n" + doc["contents"]


def encode(texts, tokenizer, model, max_length):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH):
            batch = tokenizer(texts[i:i + BATCH], padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vec = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(vec, dim=-1).numpy())
    return np.ascontiguousarray(np.concatenate(out).astype("float32"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cfg = DATASETS[args.dataset]

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    torch.set_num_threads(threads)
    torch.backends.mkldnn.enabled = False
    faiss.omp_set_num_threads(threads)
    start = time.time()

    tag = "val" if args.split == "validation" else "test"
    folder = BASE / "data/TRQA" / cfg["dir"] / args.split
    with open(folder / f"queries_{args.dataset}_{tag}.jsonl", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        queries = queries[:args.limit]
    gold = {}
    with open(folder / f"trec_qrels_{args.dataset}_{tag}.txt", encoding="utf-8") as f:
        for line in f:
            qid, _, pid, rel = line.split()
            if int(rel) > 0:
                gold.setdefault(qid, set()).add(entity_id(pid))
    assert all(q["id"] in gold for q in queries), "query without qrels"
    print(len(queries), "queries", flush=True)

    index = faiss.read_index(str(cfg["index"]))
    sample = {0, 1, index.ntotal // 4, index.ntotal // 2, 3 * index.ntotal // 4, index.ntotal - 1}
    doc_ids, samples = [], {}
    with open(cfg["corpus"], encoding="utf-8") as f:
        for pos, line in enumerate(f):
            doc = json.loads(line)
            doc_ids.append(str(doc["id"]))
            if pos in sample:
                samples[pos] = doc
    assert len(doc_ids) == index.ntotal, (len(doc_ids), index.ntotal)
    print("index and corpus loaded", index.ntotal, f"{time.time() - start:.0f}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, attn_implementation="eager").eval()

    positions = sorted(samples)
    vectors = encode([doc_text(samples[p], args.dataset) for p in positions], tokenizer, model, 512)
    for pos, vec in zip(positions, vectors):
        cosine = float(np.dot(vec, index.reconstruct(pos)))
        print(f"alignment row {pos}: cosine {cosine:.6f}", flush=True)
        assert cosine > 0.999, f"index row {pos} does not match corpus line {pos}"

    qvecs = encode([q["question"] for q in queries], tokenizer, model, 64)
    scores, ids = index.search(qvecs, max(KS))
    print("search done", f"{time.time() - start:.0f}s", flush=True)

    out = BASE / "results/phase1" / f"{args.dataset}_{args.split}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with open(out / "run.trec", "w") as run:
        for q, q_scores, q_ids in zip(queries, scores, ids):
            ranked = [doc_ids[int(i)] for i in q_ids]
            row = {"query_id": q["id"]}
            for k in KS:
                found = {entity_id(p) for p in ranked[:k]}
                row[f"recall@{k}"] = len(found & gold[q["id"]]) / len(gold[q["id"]])
            rows.append(row)
            for rank, (pid, s) in enumerate(zip(ranked, q_scores), 1):
                run.write(f"{q['id']} Q0 {pid} {rank} {float(s):.9g} contriever\n")

    result = {f"recall@{k}": 100 * float(np.mean([r[f"recall@{k}"] for r in rows])) for k in KS}
    with open(out / "per_query.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "metrics.json").write_text(json.dumps(
        {"dataset": args.dataset, "split": args.split, "queries": len(rows),
         "metrics_percent": result, "paper_table4": cfg["paper"]}, indent=2) + "\n")

    print(f"\n{args.dataset} {args.split}, {len(rows)} queries")
    print("         " + "".join(f"R@{k:<8}" for k in KS))
    print("yours    " + "".join(f"{result[f'recall@{k}']:<10.2f}" for k in KS))
    print("paper    " + "".join(f"{v:<10.2f}" for v in cfg["paper"]))
    print("results in", out)


if __name__ == "__main__":
    main()
