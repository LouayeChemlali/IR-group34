import argparse
import hashlib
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
from answer_utils import extract_answer
from selection import select_passages

GENERATION_STATS = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}

UPSTREAM = PROJECT / "code/total-recall-qa"
sys.path.insert(0, str(UPSTREAM))
from c5_task_evaluation.metrics.generation_eval_metrics import soft_exact_match
from c5_task_evaluation.prompts.prompt_templetes import SYSTEM_PROMPT_SINGLE_RETRIEVAL


def search(query, encoder, index, corpus, offsets, top_k):
    vector = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
    scores, positions = index.search(vector, top_k)
    docs = []
    for rank, (position, score) in enumerate(zip(positions[0], scores[0]), 1):
        corpus.seek(int(offsets[position]))
        doc = json.loads(corpus.readline())
        doc.update(rank=rank, score=float(score))
        docs.append(doc)
    return docs



def make_retriever(encoder, index, corpus, offsets, top_k, mode, candidate_k):
    seen_entities = set()
    searches = []

    def retrieve(query):
        count = max(top_k, candidate_k) if mode == "novelty" else top_k
        candidates = search(query, encoder, index, corpus, offsets, count)
        docs = select_passages(candidates, seen_entities, top_k) if mode == "novelty" else candidates
        seen_entities.update(entity_id(str(doc["id"])) for doc in docs)
        if mode == "novelty":
            searches.append({
                "query": query, "candidate_ids": [str(doc["id"]) for doc in candidates],
                "selected_ids": [str(doc["id"]) for doc in docs],
                "selected_ranks": [doc["rank"] for doc in docs],
                "candidate_scores": [doc["score"] for doc in candidates],
            })
        return docs

    return retrieve, searches


def generate(prompt, model, tokenizer, stops=None, max_tokens=1024, system_prompt=""):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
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
    GENERATION_STATS["llm_calls"] += 1
    GENERATION_STATS["input_tokens"] += inputs.input_ids.shape[1]
    GENERATION_STATS["output_tokens"] += output.shape[1] - inputs.input_ids.shape[1]
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def format_documents(docs):
    text = ""
    for number, doc in enumerate(docs, 1):
        title = doc.get("title", doc["contents"].split("\n")[0])
        content = doc["contents"] if "title" in doc else "\n".join(doc["contents"].split("\n")[1:])
        text += f"Doc {number} (Title: {title}) {content}\n"
    return text


def score_answer(answer, gold):
    scores = {"EM": int(soft_exact_match(answer, gold)["exact_match"])}
    for tolerance in [10, 20, 50, 90]:
        scores[f"SM{tolerance}"] = int(soft_exact_match(
            answer, gold, tolerance_pct=tolerance,
        )["soft_match"])
    return scores


def run_single(question, model, tokenizer, retrieve):
    docs = retrieve(question)
    prompt = f"<information>{format_documents(docs)}</information>\n\nQuestion: {question}"
    text = generate(prompt, model, tokenizer, system_prompt=SYSTEM_PROMPT_SINGLE_RETRIEVAL)
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    strict_answer = match.group(1).strip() if match else ""
    answer, method = extract_answer(text)
    trace = [{"query": question, "docs": docs, "output": text,
              "strict_answer": strict_answer, "answer_extraction": method}]
    return answer, trace, bool(answer)


def save_metrics(rows, output):
    metrics = {name: 100 * sum(row["scores"][name] for row in rows) / len(rows)
               for name in rows[0]["scores"]}
    summary = {"num_queries": len(rows), "metrics_percent": metrics,
               "mean_searches": sum(row["searches"] for row in rows) / len(rows)}
    for name in ["reformulations", "llm_calls", "input_tokens", "output_tokens"]:
        summary[f"mean_{name}"] = sum(row[name] for row in rows) / len(rows)
    if any("strict_scores" in row for row in rows):
        summary["strict_metrics_percent"] = {
            name: 100 * sum(row.get("strict_scores", row["scores"])[name] for row in rows) / len(rows)
            for name in ["EM", "SM10", "SM20", "SM50", "SM90"]
        }
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(output / "metrics.json")
    return summary


def run_agent(question, prompt, model, tokenizer, retrieve, max_steps,
              threshold=2/3, max_searches=20, reformulate=True):
    history = prompt + f"Question: {question}\n"
    trace, page, lookup, keyword = [], "", [], None
    lookup_position = 0
    seen, queries, titles = set(), [], []
    search_count = 0
    answer = ""
    finished = False
    step = 0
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
                if search_count >= max_searches:
                    break
                docs = retrieve(value)
                search_count += 1
                ids = {str(doc["id"]) for doc in docs}
                overlap = len(ids & seen) / len(ids)
                seen.update(ids)
                queries.append(value)
                titles.extend(doc.get("title", doc["contents"].split("\n")[0]) for doc in docs)
                observation = format_documents(docs)
                entry.update({"query": value, "docs": docs, "overlap": overlap,
                              "reformulated": False})
                if reformulate and search_count > 1 and overlap >= threshold and search_count < max_searches:
                    entry["observation"] = observation
                    trace.append(entry)
                    template = Path(__file__).with_name("reformulation_prompt.txt").read_text()
                    rewrite_prompt = template.format(
                        question=question, query=value,
                        queries="\n".join(queries[:-1]), titles="\n".join(dict.fromkeys(titles)),
                    )
                    proposed_query = generate(rewrite_prompt, model, tokenizer, ["\n\n"], 128)
                    lines = [line.strip() for line in proposed_query.splitlines() if line.strip()]
                    new_query = lines[0].strip('"\x60 ') if lines else ""
                    if not new_query or new_query.casefold() in {query.casefold() for query in queries}:
                        trace.pop()
                        entry["reformulation_skipped"] = "empty_or_repeated_query"
                        entry["proposed_query"] = proposed_query
                    else:
                        docs = retrieve(new_query)
                        search_count += 1
                        ids = {str(doc["id"]) for doc in docs}
                        new_overlap = len(ids & seen) / len(ids)
                        seen.update(ids)
                        queries.append(new_query)
                        titles.extend(doc.get("title", doc["contents"].split("\n")[0]) for doc in docs)
                        new_observation = format_documents(docs)
                        observation += f"\nReformulated search: {new_query}\n{new_observation}"
                        entry = {"step": step, "action": f"Search[{new_query}]",
                                 "query": new_query, "docs": docs, "overlap": new_overlap,
                                 "reformulated": True, "parent_query": value,
                                 "trigger_overlap": overlap, "reformulation_prompt": rewrite_prompt,
                                 "proposed_query": proposed_query}
                page = "".join(doc["contents"] if "title" in doc else
                               "\n".join(doc["contents"].split("\n")[1:]) for doc in docs)
                keyword = None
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
        if search_count >= max_searches:
            break
    if not finished:
        text = generate(history + f"Action {step + 1}: Finish[", model, tokenizer, ["]"], 32)
        answer = text.split("]")[0].strip()
        trace.append({"step": step + 1, "action": f"Finish[{answer}]",
                      "forced_finish": True, "output": text})
    return answer, trace, finished


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["wiki1", "ecommerce"])
    parser.add_argument("--method", choices=["single", "react"], default="react")
    parser.add_argument("--mode", choices=["original", "modified", "novelty"], default="modified")
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=2/3)
    parser.add_argument("--max-searches", type=int, default=20)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=0, help="0 = all questions")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    args.top_k = args.top_k or (50 if args.method == "single" else 3)

    run_id = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = args.output_dir or PROJECT / f"results/modified/{args.mode}" / f"{args.dataset}_{args.split}_{run_id}"
    output = output.resolve()
    output.relative_to(PROJECT.resolve())
    output.mkdir(parents=True, exist_ok=True)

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
        temporary = offset_path.with_name(f"{args.dataset}_offsets_{os.environ.get('SLURM_JOB_ID', os.getpid())}.npy")
        np.save(temporary, offsets)
        temporary.replace(offset_path)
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
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "model": str(model_path), "retriever": "contriever-msmarco",
        "temperature": 0.7, "top_p": 0.9, "seed": 42, "seed_per_question": "42 + question_index", "dtype": "float16",
        "query_max_length": 64, "max_new_tokens": 1024,
        "single_answer_extraction": "explicit_numeric_v2",
        "selection_policy": "keep_rank1_prefer_unseen_entities" if args.mode == "novelty" else "top_k",
        "reformulation_enabled": args.mode == "modified",
        "index": str(index_path), "corpus": str(corpus_path),
        "upstream_commit": "efd4e8ab219afa03fefde62abcdb0964ea286ef9",
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "sentence-transformers", "accelerate", "faiss-cpu"]},
    }
    owned_files = ["react.py", "retrieve.py", "answer_utils.py", "react_prompt.txt"]
    if "modified" in Path(__file__).parent.name:
        owned_files.extend(["reformulation_prompt.txt", "selection.py"])
    config["source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in owned_files
    }
    config["output_dir"] = str(output)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output settings changed. Use a new output directory.")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    prediction_path = output / "predictions.jsonl"
    rows = [json.loads(line) for line in prediction_path.read_text().splitlines()] if prediction_path.exists() else []
    done = {row["query_id"] for row in rows}
    with corpus_path.open("rb") as corpus, prediction_path.open("a") as predictions:
        for number, question in enumerate(questions):
            if question["id"] in done:
                continue
            torch.manual_seed(42 + number)
            GENERATION_STATS.update(llm_calls=0, input_tokens=0, output_tokens=0)
            retrieve, candidate_searches = make_retriever(
                encoder, index, corpus, offsets, args.top_k, args.mode, args.candidates,
            )
            if args.method == "single":
                answer, trace, finished = run_single(question["question"], model, tokenizer, retrieve)
            else:
                answer, trace, finished = run_agent(
                    question["question"], prompt, model, tokenizer, retrieve, args.steps,
                    args.threshold, args.max_searches, args.mode == "modified",
                )
            gold_answer = question["answer"]
            if isinstance(gold_answer, dict):
                gold_answer = gold_answer["value"]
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
            scores = score_answer(answer, gold_answer)
            scores["entity_recall"] = recalls[-1] if recalls else 0
            scores["redundancy"] = sum(overlaps) / len(overlaps) if overlaps else 0
            row = {
                "query_id": question["id"], "question": question["question"],
                "gold_answer": gold_answer, "answer": answer, "finished": finished,
                "searches": len(recalls), "unique_passages": len(seen),
                "reformulations": sum(entry.get("reformulated", False) for entry in trace),
                **GENERATION_STATS,
                "unique_entities": len({entity_id(pid) for pid in seen}),
                "scores": scores, "trace": trace,
            }
            if args.mode == "novelty":
                row["candidate_searches"] = candidate_searches
            if args.method == "single":
                row["strict_answer"] = trace[0]["strict_answer"]
                row["strict_scores"] = score_answer(row["strict_answer"], gold_answer)
                row["answer_extraction"] = trace[0]["answer_extraction"]
            rows.append(row)
            predictions.write(json.dumps(row) + "\n")
            predictions.flush()
            save_metrics(rows, output)
    summary = save_metrics(rows, output)
    print(json.dumps(summary, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
