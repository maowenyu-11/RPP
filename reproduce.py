"""Compute NDCG, MRR and HitRatio from the recorded test rankings."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = ['ndcg@1', 'ndcg@5', 'ndcg@10', 'mrr@5', 'mrr@10', 'hit@5']

def metrics(rows):
    if len(rows) != 200 or len({r['user_id_internal'] for r in rows}) != 200:
        raise ValueError('Expected exactly 200 distinct users')
    ranks = []
    for row in rows:
        top, target = (row['evaluator_top10'], row['target_internal'])
        if len(top) != 10 or len(set(top)) != 10:
            raise ValueError('Invalid top-10 ranking')
        rank = top.index(target) + 1 if target in top else None
        if 'target_rank_top10' in row and row['target_rank_top10'] != rank:
            raise ValueError('Recorded and recomputed target rank differ')
        ranks.append(rank)
    n = len(rows)
    out = {f'ndcg@{k}': sum((1 / math.log2(r + 1) for r in ranks if r and r <= k)) / n for k in [1, 5, 10]}
    out.update({f'mrr@{k}': sum((1 / r for r in ranks if r and r <= k)) / n for k in [5, 10]})
    out['hit@5'] = sum((bool(r and r <= 5) for r in ranks)) / n
    return out


def check_files():
    import hashlib
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for entry in manifest['files']:
        path = ROOT / entry['file']
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if path.stat().st_size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
            raise ValueError('Artifact integrity mismatch: ' + entry['file'])
    return len(manifest['files'])


def verify_rows(rows):
    from collections import Counter
    result = {}
    for field in ['prompt_candidate_ids', 'score_candidate_ids', 'candidate_ids']:
        counts = Counter()
        available = 0
        for row in rows:
            if field not in row:
                continue
            available += 1
            candidates = row[field]
            target = row['target_internal']
            position = candidates.index(target) + 1 if target in candidates else 'absent'
            counts[str(position)] += 1
        if available:
            result[field + '_target_positions'] = dict(sorted(counts.items()))
    result['prompt_score_order_mismatch_users'] = sum(
        r['prompt_candidate_ids'] != r['score_candidate_ids']
        for r in rows if 'prompt_candidate_ids' in r and 'score_candidate_ids' in r)
    result['prompt_score_set_mismatch_users'] = sum(
        set(r['prompt_candidate_ids']) != set(r['score_candidate_ids'])
        for r in rows if 'prompt_candidate_ids' in r and 'score_candidate_ids' in r)
    result['history_mismatch_users'] = sum(
        not r['history_user_matches_selected'] for r in rows if 'history_user_matches_selected' in r)
    result['top10_outside_candidate_users'] = sum(
        not set(r['evaluator_top10']).issubset(set(r.get('score_candidate_ids', r.get('candidate_ids', []))))
        for r in rows if 'score_candidate_ids' in r or 'candidate_ids' in r)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['M', 'G', 'L'])
    parser.add_argument('--method', choices=['RPP', 'RPP+'])
    parser.add_argument('--verify', action='store_true', help='Report per-round consistency details')
    parser.add_argument('--check-files', action='store_true', help='Verify the published file manifest')
    args = parser.parse_args()
    checked = check_files() if args.check_files else None
    config = json.loads((ROOT / 'config.json').read_text())
    output = []
    for run in config['runs']:
        if args.dataset and run['dataset'] != args.dataset:
            continue
        if args.method and run['method'] != args.method:
            continue
        rounds = []
        for raw in run['raw_logs']:
            rows = [json.loads(line) for line in (ROOT / raw['file']).read_text().splitlines() if line.strip()]
            record = {'round': raw['round'], **metrics(rows)}
            if args.verify:
                record['checks'] = verify_rows(rows)
            rounds.append(record)
        selected = max(rounds, key=lambda row: (row['ndcg@10'], -row['round']))
        output.append({'dataset': run['dataset'], 'method': run['method'],
                       'completed_rounds': len(rounds), 'selected_round': selected['round'],
                       **{key: selected[key] for key in KEYS},
                       **({'all_rounds': rounds, 'selected_checks': selected['checks']} if args.verify else {})})
    if not output:
        parser.error('No recorded test run matches the selection')
    if args.verify or args.check_files:
        print(json.dumps({'release_class': 'RPP/RPP+ evaluation code and records',
                          'manifest_files_checked': checked, 'runs': output}, indent=2))
    else:
        print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
