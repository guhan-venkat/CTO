"""Refits of the registry model on other samples of the training trials, for the paper's checks. Writes
predictions/refits.csv with the ROC-AUC of every refit on the fresh and development sets.

    boot, bootall     bootstrap samples of the training trials: each trial's weight is multiplied by the number of times
                      it was drawn, with the same draw for every arm (boot: the two arms on the endpoint trials;
                      bootall: the TOP-style set)
    random            5,801 trials drawn from all training trials, TOP-style labels without CTO's p-value vote
    size1000, ...     that many of the endpoint trials, endpoint label
    check             the endpoint trials unchanged, which must match registry.csv.gz

    python writeups/primary_endpoint/refits.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \\
        --cto_path cto/ --records <as in RUNS.md> --work_dir refits/ --workers 20

One file per refit is kept in --work_dir, so a rerun continues where it stopped. A bootall refit takes about 25 minutes
on one core and several GB of memory, the others a few minutes.
"""
import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import evaluate_endpoint as EV  # noqa: E402
import registry_features as RF  # noqa: E402
import registry_model as RM  # noqa: E402

TRIALS = ROOT / 'primary_endpoint' / 'trials'
D = {}  # the loaded data, shared with the forked workers


def load(args):
    studies = RF.load_studies(args.data_path)
    top = RM.load_top(args.hint_path)
    top_ids = set(top.nct_id) | RM.top_test_ids(args.hint_path)
    votes = RM.cto_votes(args.cto_path, studies, args.cto_pattern)
    records = RF.load_records(args.records)
    score = pd.concat([pd.read_csv(TRIALS / f'endpoint_{s}.csv')[['nct_id', 'phase']] for s in ['fresh', 'dev']],
                      ignore_index=True)
    train = RM.training_rows(top, votes, set(records.index), top_ids)
    no_votes = RM.training_rows(top, votes, set(records.index), top_ids, ['pvalues'])
    rows = pd.concat([train, score.assign(y=np.nan, y_cto=np.nan, weight=1.0, source='score', hint_criteria=np.nan,
                                          hint_drugdis=np.nan)[train.columns]], ignore_index=True)
    channels = RF.text_channels(rows, records)
    from_top = rows.source.eq('top').values
    drug_disease = (channels['drug'] + ' || ' + channels['cond']).values
    channels['hint_criteria'] = pd.Series(np.where(from_top, rows.hint_criteria.fillna(''), channels['criteria']))
    channels['hint_drugdis'] = pd.Series(np.where(from_top, rows.hint_drugdis, drug_disease))
    label = pd.read_csv(TRIALS / 'endpoint_train.csv').drop_duplicates('nct_id').set_index('nct_id').label
    is_train = ~rows.source.eq('score').values
    first = is_train & ~rows.nct_id.duplicated().values
    y_end = label.reindex(rows.nct_id).to_numpy(float)
    D.update(X=RF.structured(rows, records, studies), channels=channels, score=score, ids=rows.nct_id.values,
             weight=rows.weight.values, is_train=is_train, first=first, endpoint=first & ~np.isnan(y_end), y_end=y_end,
             y_top=rows.y.values, y_no_votes=np.r_[no_votes.y.values, np.full(len(score), np.nan)])


def fit(y, weight, rows):
    text = RM.text_scores(D['channels'], y, weight, rows, ~D['is_train'], D['ids']).set_index(D['X'].index)
    return RM.hgb_predict(pd.concat([D['X'], text], axis=1), y, weight, rows, ~D['is_train'])


def refit(name, folder):
    kind, k = name.split('-')
    ids, one, endpoint = D['ids'], np.ones(len(D['ids'])), D['endpoint']
    trials = np.unique(ids[D['is_train']])
    if kind == 'check':
        p = {'endpoint': fit(D['y_end'], one, endpoint), 'novote_same': fit(D['y_no_votes'], one, endpoint)}
    elif kind.startswith('boot'):
        draw = np.random.default_rng(1000 + int(k)).integers(0, len(trials), len(trials))
        times = pd.Series(np.bincount(draw, minlength=len(trials)), index=trials).reindex(ids).fillna(0).to_numpy(float)
        if kind == 'boot':
            rows = endpoint & (times > 0)
            p = {'endpoint': fit(D['y_end'], times, rows), 'novote_same': fit(D['y_no_votes'], times, rows)}
        else:
            p = {'top_style': fit(D['y_top'], D['weight'] * times, D['is_train'] & (times > 0))}
    elif kind == 'random':
        pick = np.random.default_rng(100 + int(k)).choice(trials, 5801, replace=False)
        p = {'random_novote': fit(D['y_no_votes'], one, D['first'] & np.isin(ids, pick))}
    else:
        pick = np.random.default_rng(200 + int(k)).choice(np.unique(ids[endpoint]), int(kind[4:]), replace=False)
        p = {'endpoint': fit(D['y_end'], one, endpoint & np.isin(ids, pick))}
    D['score'].assign(**p).to_csv(folder / f'{name}.part', index=False)
    os.rename(folder / f'{name}.part', folder / f'{name}.csv')
    return name


def aucs(d, column):
    """ROC-AUC over pairs from the same phase, and over all pairs."""
    pairs = [((g.label == 0).sum() * (g.label == 1).sum(), g) for _, g in d.groupby('phase')]
    within = sum(n * EV.auc(g.label.values, g[column].values) for n, g in pairs if n) / sum(n for n, _ in pairs)
    return float(within), float(EV.auc(d.label.values, d[column].values))


def summarize(folder):
    labels = {s: pd.read_csv(TRIALS / f'endpoint_{s}.csv')[['nct_id', 'phase', 'label']] for s in ['fresh', 'dev']}
    out = []
    for path in sorted(folder.glob('*.csv')):
        kind, k = path.stem.split('-')
        p = pd.read_csv(path)
        for s, lst in labels.items():
            d = lst.merge(p, on=['nct_id', 'phase'])
            out += [(kind, int(k), s, arm, *aucs(d, arm)) for arm in ['endpoint', 'novote_same', 'top_style',
                                                                      'random_novote'] if arm in p]
    return pd.DataFrame(out, columns=['kind', 'k', 'set', 'arm', 'within', 'all'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--cto_path', required=True)
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', required=True)
    parser.add_argument('--work_dir', type=Path, required=True)
    parser.add_argument('--refits', type=int, default=40)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    names = (['check-0'] + [f'random-{k}' for k in range(5)]
             + [f'size{n}-{k}' for n in (1000, 2000, 4000) for k in range(3)]
             + [f'{kind}-{k}' for kind in ('boot', 'bootall') for k in range(args.refits)])
    names = [n for n in names if not (args.work_dir / f'{n}.csv').exists()]
    if names:
        load(args)
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context('fork')) as pool:
            for f in as_completed([pool.submit(refit, n, args.work_dir) for n in names]):
                print('done', f.result(), flush=True)
    summarize(args.work_dir).to_csv(HERE / 'predictions' / 'refits.csv', index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
