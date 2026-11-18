import argparse
import importlib.metadata
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retrieve import PROJECT, DATA, REFERENCE, entity_id, load_encoder

UPSTREAM = PROJECT / "code/total-recall-qa"
sys.path.insert(0, str(UPSTREAM))
from c5_task_evaluation.metrics.generation_eval_metrics import soft_exact_match


def search(query, encoder, index, corpus, offsets, top_k):
    vector = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
    _, positions = index.search(vector, top_k)
    docs = []
    for position in positions[0]:
        corpus.seek(int(offsets[position]))
        docs.append(json.loads(corpus.readline()))
    return docs


def generate(prompt, model, tokenizer, stops, max_tokens=1024):
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=True,
            temperature=0.7, top_p=0.9, stop_strings=stops,
            tokenizer=tokenizer, pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def run_agent(question, prompt, model, tokenizer, retrieve, max_steps):
    history = prompt + f"Question: {question}\n"
    trace, page, lookup, keyword = [], "", [], None
    lookup_position = 0
    answer = ""
    finished = False
    for step in range(1, max_steps + 1):
        text = generate(history + f"Thought {step}:", model, tokenizer, [f"Observation {step}:"])
        thought, separator, action = text.strip().partition(f"Action {step}:")
        if not separator:
            thought = text.strip().split("\n")[0]
            action = generate(
                history + f"Thought {step}: {thought}\nAction {step}:",
                model, tokenizer, ["]\n", "]\n\n"],
            )
        action = action.split(f"Observation {step}:")[0].replace("\n", " ").strip()
        match = re.search(r"(\w+)\[([^\]]*)\]", action)
        observation = "Invalid action."
        entry = {"step": step, "thought": thought.strip(), "action": action}
        if match:
            action_type, value = match.groups()
            action_type = action_type.lower()
            if action_type == "search":
                docs = retrieve(value)
                observation = ""
                page = ""
                for number, doc in enumerate(docs, 1):
                    title = doc.get("title", doc["contents"].split("\n")[0])
                    content = doc["contents"] if "title" in doc else "\n".join(doc["contents"].split("\n")[1:])
                    observation += f"Doc {number} (Title: {title}) {content}\n"
                    page += content
                keyword = None
                entry.update({"query": value, "docs": docs})
            elif action_type == "lookup":
                if keyword != value:
                    keyword = value
                    lookup = [part.strip() + "." for paragraph in page.split("\n")
                              for part in paragraph.split(". ")
                              if value.lower() in part.lower()]
                    lookup_position = 0
                if lookup_position < len(lookup):
                    observation = f"(Result {lookup_position + 1} / {len(lookup)}) {lookup[lookup_position]}"
                    lookup_position += 1
                else:
                    observation = "No more results."
            elif action_type == "finish":
                answer, finished = value, True
            elif action_type == "think":
                observation = "Nice thought."
        entry["observation"] = observation
        trace.append(entry)
        if finished:
            break
        history += f"Thought {step}: {thought.strip()}\nAction {step}: {action}\nObservation {step}: {observation}\n"
    if not finished:
        text = generate(history + f"Action {max_steps + 1}: Finish[", model, tokenizer, ["]"], 32)
        answer = text.split("]")[0].strip()
    return answer, trace, finished


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["wiki1", "ecommerce"])
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=3, help="0 = all questions")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    collection = "Wiki1" if args.dataset == "wiki1" else "E-Commerce"
    tag = "val" if args.split == "validation" else "test"
    folder = REFERENCE / collection / args.split
    questions = [json.loads(line) for line in (folder / f"queries_{args.dataset}_{tag}.jsonl").read_text().splitlines()]
    if args.limit:
        questions = questions[:args.limit]
    gold = {}
    for line in (folder / f"trec_qrels_{args.dataset}_{tag}.txt").read_text().splitlines():
        qid, _, passage, relevance = line.split()
        if int(relevance) > 0:
            gold.setdefault(qid, set()).add(entity_id(passage))

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    faiss.omp_set_num_threads(threads)
    encoder = load_encoder(threads)
    if args.dataset == "wiki1":
        corpus_path = DATA / "shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
        index_path = PROJECT / "indices/indices/wiki_partial/contriever_partial/contriever_Flat.index"
    else:
        corpus_path = DATA / "ecommerce/corpus_ecommerce_rewritten.jsonl"
        index_path = PROJECT / "indices/indices/ecommerce/contriever/contriever_Flat.index"
    index = faiss.read_index(str(index_path))
    offset_path = PROJECT / "indices" / f"{args.dataset}_offsets.npy"
    if not offset_path.exists():
        offsets = np.empty(index.ntotal, dtype=np.int64)
        with corpus_path.open("rb") as corpus:
            for position in range(index.ntotal):
                offsets[position] = corpus.tell()
                corpus.readline()
        np.save(offset_path, offsets)
    offsets = np.load(offset_path, mmap_mode="r")

    model_path = DATA.parent.parent / "Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, device_map="auto",
        max_memory={device: "9GiB" for device in range(torch.cuda.device_count())},
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    torch.manual_seed(42)
    prompt = Path(__file__).with_name("react_prompt.txt").read_text()
    run_id = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = PROJECT / "results/react" / f"{args.dataset}_{args.split}_{run_id}"
    output.mkdir(parents=True)
    config = {
        **vars(args), "model": str(model_path), "retriever": "contriever-msmarco",
        "temperature": 0.7, "top_p": 0.9, "seed": 42, "dtype": "float16",
        "query_max_length": 64, "max_new_tokens": 1024,
        "index": str(index_path), "corpus": str(corpus_path),
        "upstream_commit": "efd4e8ab219afa03fefde62abcdb0964ea286ef9",
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "sentence-transformers", "accelerate", "faiss-cpu"]},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    with corpus_path.open("rb") as corpus, (output / "predictions.jsonl").open("w") as predictions:
        retrieve = lambda query: search(query, encoder, index, corpus, offsets, args.top_k)
        for question in questions:
            answer, trace, finished = run_agent(
                question["question"], prompt, model, tokenizer, retrieve, args.steps,
            )
            seen, recalls, overlaps = set(), [], []
            for entry in trace:
                if "docs" in entry:
                    ids = {str(doc["id"]) for doc in entry["docs"]}
                    overlap = len(ids & seen) / len(ids)
                    overlaps.append(overlap)
                    seen.update(ids)
                    recall = len({entity_id(pid) for pid in seen} & gold[question["id"]]) / len(gold[question["id"]])
                    recalls.append(recall)
                    entry.update({"overlap": overlap, "entity_recall": recall})
            scores = {"EM": int(soft_exact_match(answer, question["answer"])["exact_match"])}
            for tolerance in [10, 20, 50, 90]:
                scores[f"SM{tolerance}"] = int(soft_exact_match(
                    answer, question["answer"], tolerance_pct=tolerance,
                )["soft_match"])
            scores["entity_recall"] = recalls[-1] if recalls else 0
            scores["redundancy"] = sum(overlaps) / len(overlaps) if overlaps else 0
            row = {
                "query_id": question["id"], "question": question["question"],
                "gold_answer": question["answer"], "answer": answer, "finished": finished,
                "searches": len(recalls), "unique_passages": len(seen),
                "unique_entities": len({entity_id(pid) for pid in seen}),
                "scores": scores, "trace": trace,
            }
            rows.append(row)
            predictions.write(json.dumps(row) + "\n")
            predictions.flush()
    metrics = {name: 100 * sum(row["scores"][name] for row in rows) / len(rows)
               for name in rows[0]["scores"]}
    summary = {"num_queries": len(rows), "metrics_percent": metrics,
               "mean_searches": sum(row["searches"] for row in rows) / len(rows)}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
