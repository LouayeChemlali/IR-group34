import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

evidence = Path(__file__).resolve().parents[1]
report = json.loads((evidence / 'phase2_test/comparison_recall_redundancy.json').read_text())


def predictions(folder):
    with (evidence / folder / 'predictions.jsonl').open(encoding='utf-8') as file:
        return {row['query_id']: row for row in map(json.loads, file)}


def scores(rows, ids, metric):
    return np.array([rows[q]['scores'][metric] for q in ids])


def search_stats(name, rows):
    searches = [step['docs'] for row in rows.values() for step in row['trace'] if 'docs' in step]
    repeated = sum(len({doc['id'].rsplit('-', 1)[0] for doc in docs}) < 3 for docs in searches)
    ranks = [doc.get('rank', i) for docs in searches for i, doc in enumerate(docs, 1)]
    entities = np.mean([row['unique_entities'] for row in rows.values()])
    total = len(searches)
    print(f'{name} {total} {total/len(rows):.2f} {entities:.2f} {np.mean(ranks):.2f} {repeated}/{total} ({100*repeated/total:.1f}%)')


for dataset, count in [('wiki1', 169), ('ecommerce', 900)]:
    original = predictions(f'phase1_generation/{dataset}_react')
    selection = predictions(f'phase2_test/{dataset}_selection')
    ids = sorted(original)
    assert original.keys() == selection.keys() and len(ids) == count

    print(f'{dataset} ({count} questions)')
    print('metric original% selection% delta_pp p adjusted_p')
    for metric, key in [('entity_recall', 'recall_test'), ('redundancy', 'redundancy_test')]:
        old = scores(original, ids, metric)
        new = scores(selection, ids, metric)
        p = ttest_rel(new, old, alternative='two-sided').pvalue
        assert np.isclose(p, report['datasets'][dataset][key]['p_value'], rtol=1e-8, atol=0)
        print(f'{metric} {100*old.mean():.4f} {100*new.mean():.4f} {100*(new-old).mean():.4f} {p:.6g} {min(1, 2*p):.6g}')

    print('\nmetric original selection wins losses ties p adjusted_p')
    for metric in ['EM', 'SM10', 'SM20', 'SM50', 'SM90']:
        old = scores(original, ids, metric)
        new = scores(selection, ids, metric)
        wins = int(sum(new > old))
        losses = int(sum(new < old))
        pairs = wins + losses
        p = binomtest(wins, pairs, 0.5, alternative='two-sided').pvalue if pairs else 1.0
        print(f'{metric.lower()} {old.sum()} {new.sum()} {wins} {losses} {count-pairs} {p:.6g} {min(1, 10*p):.6g}')

    print('\nsystem searches per_question entities_per_question mean_rank repeated_entities')
    search_stats('original', original)
    search_stats('selection', selection)

    changed = set()
    replacements = 0
    for q in ids:
        for step in selection[q]['trace']:
            if any(doc['rank'] > 3 for doc in step.get('docs', [])):
                changed.add(q)
                replacements += 1
    total = sum(row['searches'] for row in selection.values())
    unchanged = set(ids) - changed
    same = sum(original[q]['answer'] == selection[q]['answer'] for q in unchanged)
    no_search = sum(original[q]['searches'] == selection[q]['searches'] == 0 for q in ids)
    print(f'changed searches {replacements}/{total} ({100*replacements/total:.1f}%)')
    print(f'changed questions {len(changed)}/{count}')
    print(f'same answer without replacements {same}/{len(unchanged)}')
    print(f'no search in either run {no_search}/{count}')
    for name in ['original', 'selection']:
        path = evidence / f'phase2_validation/{dataset}_{name}/metrics.json'
        validation = json.loads(path.read_text(encoding='utf-8'))
        print(f"validation sm90 {name} {validation['metrics_percent']['SM90']:.2f}%")
    print()
