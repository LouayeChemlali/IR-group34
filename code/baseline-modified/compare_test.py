import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results/reviewed_20261203"
METRICS = ["entity_recall", "EM", "SM10", "SM20", "SM50", "SM90", "redundancy"]


def compare_recall(original, modified):
    differences = modified - original
    if np.all(differences == 0):
        statistic, p_value = 0.0, 1.0
    else:
        test = ttest_rel(modified, original, alternative="two-sided")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    adjusted_p = min(1.0, 2 * p_value)
    change = float(np.mean(differences))
    conclusion = "no_clear_evidence"
    if adjusted_p < 0.05 and change > 0:
        conclusion = "improvement_supported"
    elif adjusted_p < 0.05 and change < 0:
        conclusion = "degradation_supported"
    return {
        "mean_change_percentage_points": 100 * change,
        "t_statistic": statistic if np.isfinite(statistic) else None,
        "p_value": p_value, "p_value_adjusted_for_two_datasets": adjusted_p,
        "conclusion": conclusion,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["reformulation", "selection"], default="reformulation")
    args = parser.parse_args()
    candidate_root = PROJECT / "results/entity_selection_20261207" if args.variant == "selection" else RESULTS
    report = {
        "variant": args.variant,
        "primary_metric": "entity_recall",
        "test": "paired_t_test_two_sided", "family_alpha": 0.05,
        "number_of_dataset_comparisons": 2, "datasets": {},
    }
    for dataset in ["wiki1", "ecommerce"]:
        old_folder = RESULTS / f"{dataset}_react_test"
        new_folder = candidate_root / (f"{dataset}_test" if args.variant == "selection" else f"{dataset}_modified_test")
        original_path = old_folder / "predictions.jsonl"
        modified_path = new_folder / "predictions.jsonl"
        if not modified_path.exists():
            report["datasets"][dataset] = {"status": "pending"}
            continue
        old_rows = [json.loads(line) for line in original_path.open()]
        new_rows = [json.loads(line) for line in modified_path.open()]
        old = {row["query_id"]: row for row in old_rows}
        new = {row["query_id"]: row for row in new_rows}
        if old.keys() != new.keys() or len(old_rows) != len(old) or len(new_rows) != len(new):
            report["datasets"][dataset] = {
                "status": "incomplete", "original_queries": len(old_rows),
                "modified_queries": len(new_rows),
            }
            continue
        old_config = json.loads((old_folder / "config.json").read_text())
        new_config = json.loads((new_folder / "config.json").read_text())
        for key in ["dataset", "split", "top_k", "steps", "model", "retriever",
                    "temperature", "top_p", "seed", "seed_per_question", "dtype",
                    "query_max_length", "max_new_tokens", "packages"]:
            assert old_config[key] == new_config[key], f"Different setting: {key}"
        assert old_config["source_sha256"]["react_prompt.txt"] == new_config["source_sha256"]["react_prompt.txt"]
        assert new_config["max_searches"] == 20
        if args.variant == "selection":
            assert new_config["mode"] == "novelty" and new_config["candidates"] == 10
            assert new_config["selection_policy"] == "keep_rank1_prefer_unseen_entities"
            assert not new_config["reformulation_enabled"]
        else:
            assert new_config["mode"] == "modified" and new_config["threshold"] == 2/3
        ids = sorted(old)
        original = np.array([old[qid]["scores"]["entity_recall"] for qid in ids])
        modified = np.array([new[qid]["scores"]["entity_recall"] for qid in ids])
        result = {"status": "complete", "num_queries": len(ids),
                  "recall_test": compare_recall(original, modified)}
        result["metrics_percent"] = {
            metric: {
                "original": 100 * sum(old[qid]["scores"][metric] for qid in ids) / len(ids),
                "modified": 100 * sum(new[qid]["scores"][metric] for qid in ids) / len(ids),
            } for metric in METRICS
        }
        result["mean_searches"] = {
            "original": sum(row["searches"] for row in old_rows) / len(ids),
            "modified": sum(row["searches"] for row in new_rows) / len(ids),
        }
        report["datasets"][dataset] = result
    destination = (candidate_root / ("comparison_test.json" if args.variant == "selection" else "phase2_comparison.json")).resolve()
    destination.relative_to(PROJECT.resolve())
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
