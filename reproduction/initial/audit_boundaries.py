"""Post-evaluation checks of shared endpoints and ties at the ten-request cutoff.

These diagnostics read outcomes only to audit completed predictions. They do
not reconstruct the historical access log or change any ranking or decision.
"""
import argparse
import json
from pathlib import Path

import numpy as np


METHODS = ('S', 'U', 'BIT_DIFF')
GRID = (2, 40, 20, 100)


def _check(condition, context):
    if not condition:
        raise ValueError(f'Boundary audit mismatch: {context}')


def _endpoints(paths, sources, errors, changed):
    """An endpoint may serve several longer paths, but represents one request."""
    pairs = [(p[:-1], p) for p in paths if p[:-1] in paths]
    parents = sorted({p for p, _ in pairs})
    _check(len(pairs) == 10 and len(parents) == 7, 'path pairs or distinct parent paths')
    for short, long in pairs:
        actual = errors[:, :, paths.index(short)]
        inferred = changed[:, :, paths.index(long)]
        _check(np.array_equal(actual, inferred), f'endpoint {short} and prefix of {long}')

    unique = errors[:, :, [paths.index(p) for p in parents]]
    by_source = {}
    for i, source in enumerate(sources):
        n = int(np.count_nonzero(unique[i]))
        _check(n == (9943, 10731)[i], f'{source} implied failures: {n}')
        by_source[source] = dict(distinct_endpoint_requests=unique[i].size, implied_failures=n)
    matched = len(pairs) * errors[:, :, 0].size
    failures = int(np.count_nonzero(unique))
    _check((matched, unique.size, failures) == (80000, 56000, 20674), 'endpoint totals')
    return dict(path_pairs=pairs, matched_rows=matched, distinct_endpoint_paths=parents,
                distinct_endpoint_requests=unique.size, implied_failures=failures, by_source=by_source)


def run(data: Path, scores: dict, ranks: dict, errors: np.ndarray, prev: np.ndarray) -> dict:
    """Verify the reported counts after fitting, ranking, and outcome evaluation."""
    data = Path(data)
    design = json.loads((data / 'design.json').read_bytes())
    sources, paths = design['sources'], design['paths']
    _check(sources == ['COCO', 'OI'] and len(paths) == len(set(paths)) == GRID[2], 'design')
    with np.load(data / 'outcomes.npz', allow_pickle=False) as values:
        for field, value in [('final_errors', errors), ('previous_errors', prev)]:
            _check(value.shape == GRID and np.array_equal(value, values[field]), field)
        start = values['start_errors']
        _check(start.shape == GRID and not start.any(), 'error-free starts required')
    with np.load(data / 'test_inputs.npz', allow_pickle=False) as values:
        changed = values['bitdiff']
    _check(np.array_equal(changed, prev), 'bit changes versus pre-final errors')
    endpoints = _endpoints(paths, sources, errors, changed)

    with np.load(data / 'order.npz', allow_pickle=False) as values:
        priority = values['tie']
    _check(priority.shape == GRID, 'tie priority grid')
    queues = {source: {} for source in sources}
    new = (errors > 0) & (prev == 0)
    for method in METHODS:
        q, rank = scores[method], ranks[method]
        _check(q.shape == rank.shape == GRID and np.isfinite(q).all(), f'{method} scores and ranks')
        order = np.lexsort((priority, -q), axis=-1)
        _check(np.array_equal(order.argsort(axis=-1) + 1, rank), f'{method} rank or tie priority')
        cutoff = np.take_along_axis(q, order[..., 9:11], axis=-1)
        crossing = cutoff[..., 0] == cutoff[..., 1]
        caught = (rank <= 10) & new
        # A tie wholly contained in the selected set does not cross the cutoff.
        boundary = crossing[..., None] & (q == cutoff[..., :1])
        for i, source in enumerate(sources):
            ties = int(crossing[i].sum())
            hits = int(caught[i].sum())
            expected = {'S': (1289, 1256), 'U': (1156, 1081), 'BIT_DIFF': (327, 364)}
            _check(hits == expected[method][i], f'{source} {method} new failures: {hits}')
            expected_ties = (699, 664)[i] if method == 'BIT_DIFF' else 0
            _check(ties == expected_ties, f'{source} {method} boundary ties: {ties}')
            row = dict(queues=crossing[i].size, ties_across_ranks_10_11=ties, new_failures_caught=hits)
            if method == 'BIT_DIFF':
                zero_hits = int((caught[i] & boundary[i] & (changed[i] == 0)).sum())
                _check(zero_hits == hits, f'{source} D new failures from zero-change ties: {zero_hits}')
                row['new_failures_from_zero_change_boundary_ties'] = zero_hits
            queues[source][method] = row
    return dict(status='MATCH', endpoint_prefix=endpoints, queues=queues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Completed portable or CUDA result directory')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'data')
    args = parser.parse_args()
    path = args.results / 'predictions.npz'
    if not path.is_file():
        path = args.results / 'fresh' / 'predictions.npz'
    with np.load(path, allow_pickle=False) as values:
        scores = {m: values['score_' + m] for m in METHODS}
        ranks = {m: values['rank_' + m] for m in METHODS}
    with np.load(args.data / 'outcomes.npz', allow_pickle=False) as values:
        result = run(args.data, scores, ranks, values['final_errors'], values['previous_errors'])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
