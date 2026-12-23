"""Refits of the registry model on other samples of the training trials, for the paper's checks. Writes
predictions/refits.csv with the ROC-AUC of every refit on each test set.

    boot, bootall     bootstrap samples of the training trials: each trial's weight is multiplied by the number of times
                      it was drawn, with the same draw for every arm (boot: the two arms on the endpoint trials;
                      bootall: extended TOP (top_style), TOP's own trials and CTO's label; bootpool: extended TOP with the
                      endpoint trials at weight 1, labeled by their posted results (pooled) or not (extended_top_w1);
                      bootmain: the endpoint trials, extended TOP, TOP and CTO's probability, for refits 40 to 199;
                      bootposted: extended TOP and CTO's probability with the endpoint label, for refits 40 to 199;
                      bootcto: CTO's probability as a soft label, the same with the endpoint label on the endpoint trials, and
                      the probability cut at 0.75)
    subset, subsetall 63.2% of the training trials without replacement, about as many distinct trials as a bootstrap
                      sample has, with the same draw for the endpoint trials (subset) and extended TOP (subsetall)
    random            5,801 trials drawn from all training trials, TOP-style labels without CTO's p-value vote
    size1000, ...     that many of the endpoint trials, endpoint label
    check             the endpoint trials unchanged, which must match registry.csv.gz

    python writeups/primary_endpoint/refits.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \\
        --cto_path cto/ --records <as in RUNS.md> --snapshot_records snapshot_fresh.jsonl --work_dir refits/ --workers 20

One file per refit is kept in --work_dir, so a rerun continues where it stopped. A bootall, bootpool or bootcto refit takes about
an hour on one core and several GB of memory, the others a few minutes.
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
sys.path[:0] = [str(HERE), str(ROOT / 'primary_endpoint')]
import evaluate_endpoint as EV  # noqa: E402
import learners  # noqa: E402
import registry_model as RM  # noqa: E402

TRIALS = ROOT / 'primary_endpoint' / 'trials'
KEYS = ['nct_id', 'phase', 'list', 'records']
MAIN = ['endpoint', 'top_style', 'top', 'cto_prob']  # the arms also scored on the randomized superiority trials
SUPERIORITY = ['SUPERIORITY', 'SUPERIORITY_OR_OTHER', 'SUPERIORITY_OR_OTHER_LEGACY']
D = {}  # the loaded data, shared with the forked workers


def load(args):
    learners.load(args)
    D.update(learners.D)


def fit(y, weight, rows):
    return RM.hgb_predict(learners.features(y, weight, rows), y, weight, rows, D['scored'])


def refit(name, folder):
    kind, k = name.split('-')
    ids, one = D['ids'], np.ones(len(D['ids']))
    y_end, _, endpoint = D['arms']['endpoint']
    first = D['is_train'] & ~pd.Series(ids).duplicated().values
    trials = np.unique(ids[D['is_train']])
    if kind == 'check':
        p = {'endpoint': fit(y_end, one, endpoint), 'novote_same': fit(D['y_no_votes'], one, endpoint)}
    elif kind.startswith('boot'):
        draw = np.random.default_rng(1000 + int(k)).integers(0, len(trials), len(trials))
        times = pd.Series(np.bincount(draw, minlength=len(trials)), index=trials).reindex(ids).fillna(0).to_numpy(float)
        if kind == 'boot':
            rows = endpoint & (times > 0)
            p = {'endpoint': fit(y_end, times, rows), 'novote_same': fit(D['y_no_votes'], times, rows)}
        else:
            arms = {'bootall': {'top_style': 'extended_top', 'top': 'top', 'cto': 'cto'},
                    'bootpool': {'pooled': 'pooled', 'extended_top_w1': 'extended_top_w1'},
                    'bootmain': {'endpoint': 'endpoint', 'top_style': 'extended_top', 'top': 'top', 'cto_prob': 'cto_prob'},
                    'bootposted': {k: k for k in ('pooled', 'cto_prob_posted')},
                    'bootcto': {k: k for k in ('cto_prob', 'cto_075', 'cto_prob_posted')}}[kind]
            p = {name: fit(y, weight * times, rows & (times > 0))
                 for name, (y, weight, rows) in ((n, D['arms'][a]) for n, a in arms.items())}
    elif kind.startswith('subset'):
        pick = np.random.default_rng(3000 + int(k)).choice(trials, round(0.632 * len(trials)), replace=False)
        arm, source = ('endpoint', 'endpoint') if kind == 'subset' else ('top_style', 'extended_top')
        y, weight, rows = D['arms'][source]
        p = {arm: fit(y, weight, rows & np.isin(ids, pick))}
    elif kind == 'random':
        pick = np.random.default_rng(100 + int(k)).choice(trials, 5801, replace=False)
        p = {'random_novote': fit(D['y_no_votes'], one, first & np.isin(ids, pick))}
    else:
        pick = np.random.default_rng(200 + int(k)).choice(np.unique(ids[endpoint]), int(kind[4:]), replace=False)
        p = {'endpoint': fit(y_end, one, endpoint & np.isin(ids, pick))}
    D['score'].assign(**p).to_csv(folder / f'{name}.part', index=False)
    os.rename(folder / f'{name}.part', folder / f'{name}.csv')
    return name


def aucs(d, column):
    """ROC-AUC over pairs from the same phase, and over all pairs."""
    pairs = [((g.label == 0).sum() * (g.label == 1).sum(), g) for _, g in d.groupby('phase')]
    within = sum(n * EV.auc(g.label.values, g[column].values) for n, g in pairs if n) / sum(n for n, _ in pairs)
    return float(within), float(EV.auc(d.label.values, d[column].values))


def test_sets():
    """(trials with their label, the list and the records their scores come from) of each test set, chosen as in
    make_results.py."""
    fresh, dev, human = (pd.read_csv(TRIALS / f'{f}.csv') for f in learners.LISTS.values())
    dates = pd.read_csv(HERE / 'predictions' / 'snapshot_dates.csv')
    before = dates[dates.results_first_posted_date.isna()]
    facts = pd.read_csv(HERE / 'predictions' / 'trial_facts.csv.gz').drop_duplicates('nct_id').set_index('nct_id')
    running = before[(before.primary_completion_date > '2024-10-24')
                     & (facts.primary_completion.reindex(before.nct_id).values > '2024-10-24')]
    human = human[(human.completed == 1) & human.label.isna()].assign(label=human.human_label)
    sets = {'fresh': (fresh, 'fresh', 'current'), 'dev': (dev, 'dev', 'current'),
            'fresh_oct2024': (fresh[fresh.nct_id.isin(before.nct_id)], 'fresh', 'october2024'),
            'fresh_oct2024_running': (fresh[fresh.nct_id.isin(running.nct_id)], 'fresh', 'october2024'),
            'human_completed_no_endpoint_label': (human, 'human', 'current')}
    # randomized superiority trials with at least two arms, as in make_results.py's stricter()
    chosen = facts.index[facts.allocation.eq('RANDOMIZED') & (facts.analysis_groups >= 2)
                         & facts.analysis_type.isin(SUPERIORITY)]
    for k in ('fresh', 'fresh_oct2024'):
        d, name, records = sets[k]
        sets[f'{k}_randomized_superiority'] = d[d.nct_id.isin(chosen)], name, records
    return {k: (d[['nct_id', 'phase', 'label']], name, records) for k, (d, name, records) in sets.items()}


def summarize(folder):
    out, sets = [], test_sets()
    for path in sorted(folder.glob('*.csv')):
        kind, k = path.stem.split('-')
        p = pd.read_csv(path)
        for s, (lst, name, records) in sets.items():
            d = lst.merge(p[(p.list == name) & (p.records == records)], on=['nct_id', 'phase'])
            out += [(kind, int(k), s, arm, *aucs(d, arm)) for arm in p if arm not in KEYS and (
                not s.endswith('superiority') or kind in ('boot', 'bootall', 'bootmain', 'bootcto') and arm in MAIN)]
    return pd.DataFrame(out, columns=['kind', 'k', 'set', 'arm', 'within', 'all'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--cto_path', required=True)
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', required=True)
    parser.add_argument('--snapshot_records', required=True, help="snapshot_records.py's output")
    parser.add_argument('--work_dir', type=Path, required=True)
    parser.add_argument('--refits', type=int, default=40)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    names = (['check-0'] + [f'random-{k}' for k in range(5)]
             + [f'size{n}-{k}' for n in (1000, 2000, 4000) for k in range(3)]
             + [f'{kind}-{k}' for kind in ('subset', 'subsetall') for k in range(5)]
             + [f'{kind}-{k}' for kind in ('boot', 'bootall', 'bootpool', 'bootcto') for k in range(args.refits)]
             + [f'{kind}-{k}' for kind, last in (('bootmain', 200), ('bootposted', 150)) for k in range(args.refits, last)])
    names = [n for n in names if not (args.work_dir / f'{n}.csv').exists()]
    if names:
        load(args)
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context('fork')) as pool:
            for f in as_completed([pool.submit(refit, n, args.work_dir) for n in names]):
                print('done', f.result(), flush=True)
    summarize(args.work_dir).to_csv(HERE / 'predictions' / 'refits.csv', index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
