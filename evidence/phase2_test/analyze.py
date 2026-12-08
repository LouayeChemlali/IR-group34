import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

EVIDENCE = Path(__file__).resolve().parents[1]
report = json.loads((EVIDENCE / 'phase2_test/comparison_recall_redundancy.json').read_text())

print('Paired two-sided t-tests on complete test sets')
print('Bonferroni correction across two datasets within each metric')
print('Recall: primary; redundancy: exploratory secondary analysis')
print('Significance: adjusted p < 0.05')
print()
print(f"{'Dataset':12} {'Metric':14} {'N':>4} {'Original %':>11} {'Selection %':>12} {'Delta pp':>10} {'Raw p':>13} {'Adjusted p':>13}")

for dataset in ['wiki1', 'ecommerce']:
    original_path = EVIDENCE / f'phase1_generation/{dataset}_react/predictions.jsonl'
    selection_path = EVIDENCE / f'phase2_test/{dataset}_selection/predictions.jsonl'
    original = {row['query_id']: row for row in map(json.loads, original_path.read_text(encoding='utf-8').splitlines())}
    selection = {row['query_id']: row for row in map(json.loads, selection_path.read_text(encoding='utf-8').splitlines())}
    assert original.keys() == selection.keys()
    ids = sorted(original)
    assert len(ids) == {'wiki1': 169, 'ecommerce': 900}[dataset]
    for metric, key in [('entity_recall', 'recall_test'), ('redundancy', 'redundancy_test')]:
        old = np.array([original[q]['scores'][metric] for q in ids])
        new = np.array([selection[q]['scores'][metric] for q in ids])
        test = ttest_rel(new, old, alternative='two-sided')
        adjusted_p = min(1.0, 2 * test.pvalue)
        assert np.isclose(test.pvalue, report['datasets'][dataset][key]['p_value'], rtol=1e-8, atol=0)
        print(f'{dataset:12} {metric:14} {len(ids):4d} {100*old.mean():11.4f} {100*new.mean():12.4f} {100*(new-old).mean():10.4f} {test.pvalue:13.6g} {adjusted_p:13.6g}')
