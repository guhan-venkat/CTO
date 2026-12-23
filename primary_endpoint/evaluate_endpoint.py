"""ROC-AUC of trial-outcome predictions against a label column, with paired bootstrap intervals.

    python primary_endpoint/evaluate_endpoint.py --labels primary_endpoint/trials/endpoint_fresh.csv \\
        --predictions registry_predictions.csv \\
        --hint hint_endpoint='hint_preds/endpoint_s*.csv' hint_top='hint_preds/top_s*.csv' \\
        --compare top_label:endpoint_label hint_endpoint:endpoint_label hint_top:endpoint_label

--predictions takes CSVs with nct_id, phase and one column per model (registry_model.py writes top_label and
endpoint_label). --hint takes name=glob pairs of train_hint.py outputs; the seeds a glob matches are averaged per trial
and phase. --compare a:b reports AUC(b) - AUC(a) with a 95% interval from 2,000 paired resamples of trials, on the
trials both models scored: over all trials, within phases, and for each phase. Rows are ordered by nct_id and phase
before resampling, so the intervals do not depend on file order. --label_column scores against another column of
--labels than label, such as cto_label in the trial lists or a label variant (label_superiority, label_first); trials
without that label are skipped.

The "within" row counts only (failure, success) pairs from the same phase. The "all" row also counts pairs from
different phases, so a model gains there by ranking one phase above another, which says nothing about which trial of a
phase will fail. Read the two together.

A phase row needs at least 30 trials and both classes; the Phase I rows of the fresh set (32 trials, 7 of them
HINT-readable) are at or under that size, so read them as very wide or missing.
"""
import argparse
import glob

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MIN_TRIALS = 30


def auc(y, p, groups=None):
    """ROC-AUC of p for the 0/1 labels y; with groups, over the (failure, success) pairs of the same group only."""
    y, p = np.asarray(y), np.asarray(p)
    groups = np.zeros(len(y), int) if groups is None else np.asarray(groups)
    ordered = pairs = 0.0
    for g in np.unique(groups):
        yg = y[groups == g]
        n1 = int(yg.sum())
        ordered += rankdata(p[groups == g])[yg == 1].sum() - n1 * (n1 + 1) / 2
        pairs += n1 * (len(yg) - n1)
    return float(ordered / pairs) if pairs else float('nan')


def paired_delta(y, a, b, resamples=2000, seed=0, groups=None):
    """AUC(b) - AUC(a) and its 95% paired bootstrap interval; with groups, both are within-group AUCs."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    groups = np.zeros(len(y), int) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    deltas = []
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        deltas.append(auc(y[i], b[i], groups[i]) - auc(y[i], a[i], groups[i]))
    low, high = np.nanpercentile(deltas, [2.5, 97.5])
    return auc(y, b, groups) - auc(y, a, groups), float(low), float(high)


def average_seeds(pattern, name):
    """Mean HINT probability per (nct_id, phase) over the seed files matching pattern."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    preds = pd.concat([pd.read_csv(f) for f in files])
    return preds.groupby(['nct_id', 'phase']).prob.mean().rename(name).reset_index()


def compare(df, a, b, resamples=2000):
    """One row per group: all trials, within phases (same-phase pairs only), then each phase with enough trials of both
    classes."""
    d = df.dropna(subset=[a, b]).sort_values(['nct_id', 'phase'])
    rows = []
    for group, q in [('all', d), ('within', d)] + [(p, d[d.phase == p]) for p in ['I', 'II', 'III']]:
        if len(q) < MIN_TRIALS or q.label.nunique() < 2:
            continue
        phases = q.phase.values if group == 'within' else None
        delta, low, high = paired_delta(q.label.values, q[a].values, q[b].values, resamples, groups=phases)
        rows.append({'model': b, 'baseline': a, 'phase': group, 'n': len(q), 'auc_model': auc(q.label, q[b], phases),
                     'auc_baseline': auc(q.label, q[a], phases), 'delta': delta, 'ci_low': low, 'ci_high': high})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--labels', required=True, help='CSV with nct_id and a label column')
    parser.add_argument('--label_column', default='label', help='column of --labels to score against')
    parser.add_argument('--predictions', nargs='*', default=[], help='CSVs with nct_id, phase and model columns')
    parser.add_argument('--hint', nargs='*', default=[], help='name=glob of train_hint.py outputs')
    parser.add_argument('--compare', nargs='+', required=True, help='a:b pairs, reported as AUC(b) - AUC(a)')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--save_path')
    args = parser.parse_args(argv)
    if not args.predictions and not args.hint:
        parser.error('give --predictions, --hint or both')

    labels = pd.read_csv(args.labels).drop_duplicates('nct_id')
    if args.label_column not in labels:
        parser.error(f'{args.labels} has no column {args.label_column}')
    labels = labels[['nct_id', args.label_column]].rename(columns={args.label_column: 'label'}).dropna()
    labels['label'] = labels.label.astype(int)
    df = None
    tables = [pd.read_csv(p) for p in args.predictions]
    tables += [average_seeds(pattern, name) for name, pattern in (h.split('=', 1) for h in args.hint)]
    for t in tables:
        df = t if df is None else df.merge(t, on=['nct_id', 'phase'], how='outer')
    df = df.merge(labels, on='nct_id')

    rows = []
    for pair in args.compare:
        a, b = pair.split(':')
        rows += compare(df, a, b, args.resamples)
    out = pd.DataFrame(rows)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(out.round(3).to_string(index=False))
    if args.save_path:
        out.to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
