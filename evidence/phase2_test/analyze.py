import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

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

    print()
    print('Exploratory two-sided exact sign tests, Bonferroni across 10 comparisons')
    print('Wins and losses refer to selection compared with original ReAct.')
    print(f"{'Metric':8} {'Original':>8} {'Selection':>9} {'Wins':>6} {'Losses':>6} {'Ties':>6} {'Raw p':>12} {'Adjusted p':>12}")
    for metric in ['EM', 'SM10', 'SM20', 'SM50', 'SM90']:
        old = np.array([original[q]['scores'][metric] for q in ids])
        new = np.array([selection[q]['scores'][metric] for q in ids])
        wins = int(sum(new > old))
        losses = int(sum(new < old))
        pairs = wins + losses
        p = binomtest(wins, pairs, 0.5, alternative='two-sided').pvalue if pairs else 1.0
        print(f'{metric:8} {old.sum():8} {new.sum():9} {wins:6} {losses:6} {len(ids)-pairs:6} {p:12.6g} {min(1, 10*p):12.6g}')

    print(f'\n{dataset} test: search behaviour')
    for name, rows in [('Original', original), ('Selection', selection)]:
        searches = [step['docs'] for row in rows.values() for step in row['trace'] if 'docs' in step]
        repeated = sum(len({doc['id'].rsplit('-', 1)[0] for doc in docs}) < 3 for docs in searches)
        ranks = [doc.get('rank', i) for docs in searches for i, doc in enumerate(docs, 1)]
        entities = np.mean([row['unique_entities'] for row in rows.values()])
        print(f'{name}: {len(searches)} searches, {len(searches)/len(ids):.2f} per question, '
              f'{entities:.2f} unique entities per question, mean rank {np.mean(ranks):.2f}')
        print(f'  Searches with repeated entities: {repeated}/{len(searches)} ({100*repeated/len(searches):.1f}%)')

    changed = set()
    replacements = 0
    for q in ids:
        for step in selection[q]['trace']:
            if any(doc['rank'] > 3 for doc in step.get('docs', [])):
                changed.add(q)
                replacements += 1
    total = sum(selection[q]['searches'] for q in ids)
    unchanged = set(ids) - changed
    same = sum(original[q]['answer'] == selection[q]['answer'] for q in unchanged)
    no_search = sum(original[q]['searches'] == selection[q]['searches'] == 0 for q in ids)
    print(f'Selection searches replacing at least one top-three passage: {replacements}/{total} ({100*replacements/total:.1f}%)')
    print(f'Questions with replacements: {len(changed)}/{len(ids)}')
    print(f'Identical answers among questions without replacements: {same}/{len(unchanged)}')
    print(f'No search in either run: {no_search}/{len(ids)}')
    for name in ['original', 'selection']:
        path = EVIDENCE / f'phase2_validation/{dataset}_{name}/metrics.json'
        validation = json.loads(path.read_text(encoding='utf-8'))
        print(f"Validation SM90 ({name}): {validation['metrics_percent']['SM90']:.2f}%")
    print()
