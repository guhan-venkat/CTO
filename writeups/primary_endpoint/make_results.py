"""Every number in the write-up's tables, recomputed from the predictions in predictions/ and the trial lists in
primary_endpoint/trials/, with evaluate_endpoint.py's paired bootstrap (2,000 resamples). Writes figdata/results.json
(read by make_figs.py) and prints the tables. RUNS.md has the command behind each prediction column. The comparisons
run in --jobs processes; the numbers do not depend on how many.

    python writeups/primary_endpoint/make_results.py
"""
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import evaluate_endpoint as EV  # noqa: E402

PRED, TRIALS = HERE / 'predictions', ROOT / 'primary_endpoint' / 'trials'
COLS = ['model', 'baseline', 'phase', 'n', 'auc_model', 'auc_baseline', 'delta', 'ci_low', 'ci_high']


def seed_mean(path, prefix):
    """Per-seed predictions (arm, seed, nct_id, phase, prob) averaged over seeds, one column per arm."""
    d = pd.read_csv(path)
    m = d.groupby(['arm', 'nct_id', 'phase']).prob.mean().unstack('arm')
    return m.rename(columns=lambda a: f'{prefix}_{a}').reset_index()


def labeled(P, lst, label, trials=None):
    """Predictions of the trials in lst that have this label, with the label in the column label."""
    d = P.merge(lst[['nct_id', 'phase', label]].dropna().rename(columns={label: 'label'}), on=['nct_id', 'phase'])
    if trials is not None:
        d = d[d.nct_id.isin(trials)]
    return d.assign(label=d.label.astype(int))


def auc_ci(y, p, resamples=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    boot = []
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        boot.append(EV.auc(y[i], p[i]))
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return EV.auc(y, p), float(low), float(high)


def lowest_tenth(d, model, baseline, within, resamples=2000, seed=0):
    """Share of trials that missed their endpoint among the tenth each model scores lowest, and the difference. With
    within, the tenth is taken inside each phase, so a model cannot gain by scoring one phase below another."""
    y, m, b = d.label.values, d[model].values, d[baseline].values
    g = d.phase.values if within else np.zeros(len(d))

    def missed(p, i):
        low = []
        for k in np.unique(g[i]):
            rows = i[g[i] == k]
            low.append(rows[np.argsort(p[rows], kind='stable')[:len(rows) // 10]])
        return 1 - y[np.concatenate(low)].mean()
    every, rng = np.arange(len(d)), np.random.default_rng(seed)
    boot = [missed(m, i) - missed(b, i) for i in (rng.integers(0, len(d), len(d)) for _ in range(resamples))]
    return {'model': model, 'baseline': baseline, 'pairs': 'within' if within else 'all', 'all': float(1 - y.mean()),
            'missed_model': float(missed(m, every)), 'missed_baseline': float(missed(b, every)),
            'delta': float(missed(m, every) - missed(b, every)),
            **dict(zip(['ci_low', 'ci_high'], np.percentile(boot, [2.5, 97.5]).tolist()))}


def label_check(lists, human, P):
    """Agreement of the endpoint label with the published outcomes in label_check/, with exact 95% intervals; the
    published outcomes of the completed trials that CTO's human labels call successes and the endpoint label failures;
    and the registry models scored against the published outcomes."""
    d = pd.read_csv(HERE / 'label_check' / 'published_outcomes.csv').merge(lists, on='nct_id', validate='1:1')
    d['read'] = d.overall.map({'M': 1, 'N': 0})
    out = {'trials': len(d), 'no_success_rule': int(d.read.isna().sum())}
    for name, e in [('all', d), ('outside_source', d[d.outside_source == 1])]:
        e = e[e.read.notna()]
        same, met, label = int((e.read == e.label).sum()), e.read.mean(), e.label.mean()
        chance = met * label + (1 - met) * (1 - label)
        ci = binomtest(same, len(e)).proportion_ci(method='exact')
        out[name] = {'n': len(e), 'agree': same, 'share': same / len(e), 'ci_low': ci.low, 'ci_high': ci.high,
                     'kappa': (same / len(e) - chance) / (1 - chance),
                     'met_but_label_0': int(((e.read == 1) & (e.label == 0)).sum()),
                     'missed_but_label_1': int(((e.read == 0) & (e.label == 1)).sum())}
        e = e[e.label.eq(0) & e.nct_id.isin(human.nct_id[human.human_label.eq(1) & human.completed.eq(1)])]
        out[name]['human_success_label_0'] = {'n': len(e), 'missed': int((e.read == 0).sum())}
    d = d[d.read.notna()].merge(P, on=['nct_id', 'phase'])
    out['models'] = [EV.compare(d.assign(label=d.read.astype(int))[['nct_id', 'phase', 'label', b, 'endpoint_label']], b,
                                'endpoint_label') for b in ['top_label', 'cto_label']]
    return out


def contrast(d, weights, within, resamples=2000):
    """A weighted sum of the ROC-AUCs of several models on the same trials, with its 95% paired bootstrap interval."""
    X, y, phase, w = d[list(weights)].values, d.label.values, d.phase.values, np.array(list(weights.values()))

    def value(i):
        total, pairs = 0.0, 0
        for rows in ([i[phase[i] == p] for p in np.unique(phase[i])] if within else [i]):
            n = (y[rows] == 1).sum() * (y[rows] == 0).sum()
            if n:
                total += n * sum(wk * EV.auc(y[rows], X[rows, k]) for k, wk in enumerate(w))
                pairs += n
        return total / pairs

    rng = np.random.default_rng(0)
    low, high = np.percentile([value(rng.integers(0, len(d), len(d))) for _ in range(resamples)], [2.5, 97.5])
    return {'n': len(d), 'pairs': 'within' if within else 'all', 'value': value(np.arange(len(d))), 'ci_low': low,
            'ci_high': high}


def refit_summary(res):
    """refits.csv (refits.py): mean ROC-AUC of the models trained on random or smaller sets of trials, and the main
    differences with an interval that adds the variance across bootstrap samples of the training trials."""
    r = pd.read_csv(PRED / 'refits.csv')
    small = r[r.kind.str.startswith(('random', 'size'))].groupby(['set', 'kind'])[['within', 'all']].mean()
    out = {'mean_auc': {f'{s} {k}': v for (s, k), v in small.to_dict('index').items()}, 'both_sources': []}
    for (name, pairs), (model, baseline, m, b) in itertools.product(
            itertools.product(['fresh', 'dev'], ['within', 'all']),
            [('endpoint_label', 'top_label', 'endpoint', 'top_style'),
             ('endpoint_label_same5801', 'top_label_no_pvotes_same5801', 'endpoint', 'novote_same')]):
        p = r[(r.set == name) & r.kind.str.startswith('boot')].pivot_table(index='k', columns='arm', values=pairs)
        change = (p[m] - p[b]).dropna()
        row = next(x for x in res[f'{name}_endpoint']
                   if (x['model'], x['baseline'], x['phase']) == (model, baseline, pairs))
        sd_test, sd_train = (row['ci_high'] - row['ci_low']) / (2 * 1.96), float(change.std())
        half = 1.96 * np.hypot(sd_test, sd_train)
        out['both_sources'].append({'set': name, 'pairs': pairs, 'model': model, 'baseline': baseline,
                                    'refits': len(change), 'sd_test': sd_test, 'sd_train': sd_train,
                                    'delta': row['delta'], 'ci_low': row['delta'] - half,
                                    'ci_high': row['delta'] + half})
    return out


def sponsor_bootstrap(d, model, baseline, resamples=2000, seed=0):
    """The all-pairs difference with whole sponsors resampled, since one sponsor's trials are not independent."""
    y, m, b = d.label.values, d[model].values, d[baseline].values
    rows = [np.flatnonzero(c) for c in (d.sponsor.values == s for s in d.sponsor.unique())]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(resamples):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        boot.append(EV.auc(y[i], m[i]) - EV.auc(y[i], b[i]))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {'sponsors': len(rows), 'delta': EV.auc(y, m) - EV.auc(y, b), 'ci_low': float(low), 'ci_high': float(high)}


def stricter(lst, facts):
    """The trial list with stricter versions of the label, and with trials left out, one column each."""
    d = lst.merge(facts, on='nct_id', how='left')
    d['below_025'] = (d.p_value < 0.025).astype(int)
    d['divided_alpha'] = (d.p_value < 0.05 / d.n_analyses).astype(int)
    d['one_analysis'] = d.label.where(d.n_analyses == 1)
    d['completed_only'] = d.label.where(d.status == 'COMPLETED')
    return d


STRICTER = ['below_025', 'divided_alpha', 'label_all_primary', 'one_analysis', 'completed_only']


def plan(fresh, dev, human):
    """(key, list, label column, model pairs, trials to keep) of every comparison table."""
    main = [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label'), ('top_label', 'cto_label')]
    # where the gain comes from: the trials, then the label of TOP's trials and of the others, with and without
    # CTO's p-value vote in the estimate of TOP's label
    novote, one = 'top_label_no_pvotes_same5801', 'endpoint_label_same5801'
    split = [('top_label_no_pvotes', 'top_label'), ('top_label_no_pvotes', 'top_label_same5801'),
             ('top_label_no_pvotes', novote), ('top_label_no_pvotes', one),
             ('top_label_completed', 'endpoint_label'), ('top_label_no_pvotes_completed', 'endpoint_label'),
             ('top_label_no_pvotes', 'top_label_no_pvotes_completed'), ('top_label', 'top_label_completed'),
             (novote, one), (novote, 'endpoint_on_top_same5801'), (novote, 'endpoint_on_pool_same5801'),
             ('endpoint_on_pool_same5801', one), ('endpoint_on_top_same5801', one), (novote, 'top_label_same5801'),
             ('top_label', 'top_label_no_pool'), ('top_label_no_pool', 'endpoint_label'),
             ('top_label', 'top_label_same5801'), ('top_label_same5801', 'endpoint_label_same5801'),
             ('top_label_same1758', 'endpoint_label_same1758'), ('cto_label', 'cto_label_same5801'),
             ('cto_label_same5801', 'endpoint_label_same5801'), ('top_label', 'top_label_same1758')]
    checks = [('top_label_sanitize_all', 'endpoint_label_sanitize_all'),
              ('top_label_no_outcomes', 'endpoint_label_no_outcomes'), ('top_label', 'endpoint_label_first'),
              ('endpoint_label', 'endpoint_label_first'), ('top_label_old', 'endpoint_label_old'),
              ('endpoint_label_old', 'endpoint_label')]
    models = [('biobert_top', 'biobert_endpoint'), ('biobert_endpoint', 'endpoint_label')]
    hint = [('hint_endpoint', 'endpoint_label'), ('hint_top', 'endpoint_label'), ('hint_top', 'hint_endpoint'),
            ('top_label', 'endpoint_label'), ('hint_endpoint', 'endpoint_label_same1758'),
            ('hint_endpoint', 'endpoint_label_hint3414'), ('spot_top', 'spot_endpoint'),
            ('spot_endpoint', 'endpoint_label'),
            ('spot_endpoint', 'endpoint_label_hint3414'), ('spot_top', 'endpoint_label'),
            ('top_label_no_pool', 'endpoint_label'), ('hint_endpoint', 'endpoint_label_hint_inputs'),
            ('endpoint_label_hint_inputs', 'endpoint_label_hint3414')] + models
    completed = set(human.nct_id[human.completed == 1])
    # every completed human-labeled trial with an endpoint label is labeled success, so the clean check of the human
    # failures uses the completed trials without one
    unlabeled = set(human.nct_id[(human.completed == 1) & human.label.isna()])
    jobs = []
    for name, lst in [('fresh', fresh), ('dev', dev)]:
        jobs += [(f'{name}_endpoint', lst, 'label', main + split + checks + models, None),
                 (f'{name}_label_superiority', lst, 'label_superiority',
                  [('top_label', 'endpoint_label_superiority'), ('top_label', 'endpoint_label')], None),
                 (f'{name}_label_first', lst, 'label_first',
                  [('top_label', 'endpoint_label_first'), ('top_label', 'endpoint_label'),
                   ('endpoint_label', 'endpoint_label_first')], None),
                 (f'{name}_hint_subset', lst, 'label', hint, set(lst.nct_id[lst.hint_readable == 1]))]
        jobs += [(f'{name}_{c}', lst, c, [('top_label', 'endpoint_label')], None) for c in STRICTER]
    # the fresh trials scored from their records in the October 2024 snapshot, without the few whose results were posted
    # by then, and of these the ones whose primary completion came later, both in the snapshot and in today's record
    dates = pd.read_csv(PRED / 'snapshot_dates.csv')
    before = dates[dates.results_first_posted_date.isna()]
    now = pd.read_csv(PRED / 'trial_facts.csv.gz').drop_duplicates('nct_id').set_index('nct_id').primary_completion
    running = before[(before.primary_completion_date > '2024-10-24')
                     & (now.reindex(before.nct_id).values > '2024-10-24')]
    then = [('top_label_oct2024', 'endpoint_label_oct2024'), ('cto_label_oct2024', 'endpoint_label_oct2024'),
            ('top_label_no_pvotes_same5801_oct2024', 'endpoint_label_oct2024'), ('top_label', 'endpoint_label'),
            ('cto_label', 'endpoint_label'), ('top_label', 'top_label_oct2024'),
            ('endpoint_label', 'endpoint_label_oct2024'), ('cto_label', 'cto_label_oct2024')]
    jobs += [('fresh_oct2024', fresh, 'label', then, set(before.nct_id)),
             ('fresh_oct2024_running', fresh, 'label', then, set(running.nct_id)),
             ('fresh_oct2024_hint', fresh, 'label', [('hint_endpoint', 'endpoint_label_oct2024')],
              set(before.nct_id) & set(fresh.nct_id[fresh.hint_readable == 1]))]
    jobs += [('dev_cto_label', dev, 'cto_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label'),
                                                  ('top_label', 'cto_label')], None),
             ('human_all', human, 'human_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label')],
              None),
             ('human_completed', human, 'human_label', [('top_label', 'endpoint_label'),
                                                        ('cto_label', 'endpoint_label')], completed),
             ('human_completed_no_endpoint_label', human, 'human_label',
              [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label'), ('top_label', 'top_label_same5801'),
               ('top_label_same5801', 'endpoint_label_same5801'),
               ('top_label_no_pvotes_same5801', 'endpoint_label_same5801')], unlabeled)]
    cross = [('fresh', fresh, 'label', None), ('dev', dev, 'label', None), ('dev', dev, 'cto_label', None),
             ('human', human, 'human_label', None), ('human completed', human, 'human_label', completed),
             ('human completed, no endpoint label', human, 'human_label', unlabeled)]
    return jobs, cross


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', type=int, default=4, help='processes')
    args = parser.parse_args()
    P = pd.read_csv(PRED / 'registry.csv.gz')
    for name in ['hint', 'biobert', 'spot']:
        P = P.merge(seed_mean(PRED / f'{name}.csv.gz', name), on=['nct_id', 'phase'], how='left')
    fresh, dev, human = (pd.read_csv(TRIALS / f'{f}.csv') for f in ['endpoint_fresh', 'endpoint_dev', 'human_labeled'])
    facts = pd.read_csv(PRED / 'trial_facts.csv.gz')
    fresh, dev = stricter(fresh, facts), stricter(dev, facts)
    tables, cross = plan(fresh, dev, human)
    res = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = {key: [pool.submit(EV.compare, d[['nct_id', 'phase', 'label', a, b]], a, b) for a, b in pairs]
                for key, d, pairs in [(k, labeled(P, lst, label, trials), pairs)
                                      for k, lst, label, pairs, trials in tables]}
        cells = []
        for name, lst, label, trials in cross:  # every registry model on every label
            d = labeled(P, lst, label, trials)
            for m in ['top_label', 'cto_label', 'endpoint_label']:
                cells.append(({'set': name, 'label': label, 'model': m, 'n': len(d),
                               'failures': int((d.label == 0).sum())},
                              pool.submit(auc_ci, d.label.values, d[m].values)))
        sets = {'fresh': labeled(P, fresh, 'label').merge(facts[['nct_id', 'sponsor']], on='nct_id'),
                'dev': labeled(P, dev, 'label').merge(facts[['nct_id', 'sponsor']], on='nct_id')}
        extra = {name: {'lowest_tenth': [pool.submit(lowest_tenth, d, 'endpoint_label', b, w)
                                         for b in ['top_label', 'cto_label'] for w in [False, True]],
                        'sponsor_bootstrap': [pool.submit(sponsor_bootstrap, d, 'endpoint_label', 'top_label')]}
                 for name, d in sets.items()}
        # do p-values in the labels and keeping only the trials that have one add more together than apart, and is the
        # gain larger on the October 2024 records?
        steps = {'top_label': -1, 'top_label_no_pvotes_same5801': -1, 'top_label_no_pvotes': 1}
        then = {'endpoint_label_oct2024': 1, 'top_label_oct2024': -1, 'endpoint_label': -1, 'top_label': 1}
        before = set(pd.read_csv(PRED / 'snapshot_dates.csv').query('results_first_posted_date.isna()').nct_id)
        parts = {f'interaction {name} {end}': (sets[name], {end: 1, **steps})
                 for name in sets for end in ['endpoint_label_same5801', 'top_label_same5801']}
        parts['gain on October 2024 records minus current'] = (sets['fresh'][sets['fresh'].nct_id.isin(before)], then)
        parts = {k: [pool.submit(contrast, d, w, within) for within in [True, False]] for k, (d, w) in parts.items()}
        for key, futures in rows.items():
            res[key] = [r for f in futures for r in f.result()]
            print(f'== {key}\n' + pd.DataFrame(res[key])[COLS].round(3).to_string(index=False), flush=True)
        res['cross'] = [{**c, **dict(zip(['auc', 'ci_low', 'ci_high'], f.result()))} for c, f in cells]
        res['extra'] = {name: {k: [f.result() for f in fs] for k, fs in e.items()} for name, e in extra.items()}
        res['contrasts'] = {k: [f.result() for f in fs] for k, fs in parts.items()}
        for k, v in res['contrasts'].items():
            print('==', k, [f"{x['pairs']} {x['value']:+.3f} [{x['ci_low']:+.3f}, {x['ci_high']:+.3f}]" for x in v])
    # a ranking by phase alone, with the development set's share of met endpoints, and the probabilities' accuracy
    rate = dev.groupby('phase').label.mean()
    for name, lst in [('fresh', fresh), ('dev', dev)]:
        d, same_phase = sets[name], sets[name].groupby(['phase', 'label']).size().unstack().prod(axis=1).sum()
        res['extra'][name] |= {
            'phase_only_auc': EV.auc(lst.label, lst.phase.map(rate)),
            'phase_only_auc_hint_subset': EV.auc(*(lambda h: (h.label, h.phase.map(rate)))(lst[lst.hint_readable == 1])),
            'within_phase_share_of_pairs': float(same_phase / ((d.label == 0).sum() * (d.label == 1).sum())),
            'brier': {m: float(((d[m] - d.label) ** 2).mean()) for m in ['top_label', 'cto_label', 'endpoint_label']},
            'mean_prediction': {m: float(d[m].mean()) for m in ['top_label', 'cto_label', 'endpoint_label']}}
    dates = pd.read_csv(PRED / 'snapshot_dates.csv')
    res['primary_outcomes_changed'] = float(1 - dates.same_primary_outcomes.mean())
    print('== fresh trials whose primary outcomes changed since the snapshot', res['primary_outcomes_changed'])
    res['refits'] = refit_summary(res)
    print('== refits', json.dumps(res['refits'], indent=1))
    res['label_check'] = label_check(pd.concat([fresh, dev])[['nct_id', 'phase', 'label']], human, P)
    print('== label check', json.dumps(res['label_check'], indent=1))
    print('== extra\n' + json.dumps(res['extra'], indent=1), flush=True)
    c = pd.DataFrame(res['cross'])
    c['cell'] = [f'{a:.3f} [{lo:.3f}, {hi:.3f}]' for a, lo, hi in zip(c.auc, c.ci_low, c.ci_high)]
    print('== cross table\n' + c.pivot_table(index='model', columns=['set', 'label'], values='cell', aggfunc='first')
          .to_string(), flush=True)

    # registry, HINT, BioBERT and SPOT on the same HINT-readable fresh trials
    arms = {'registry_top': 'top_label', 'registry_endpoint': 'endpoint_label', 'hint_top': 'hint_top',
            'hint_endpoint': 'hint_endpoint', 'biobert_top': 'biobert_top', 'biobert_endpoint': 'biobert_endpoint',
            'spot_top': 'spot_top', 'spot_endpoint': 'spot_endpoint'}
    d = labeled(P, fresh, 'label', set(fresh.nct_id[fresh.hint_readable == 1])).dropna(subset=list(arms.values()))
    res['fresh_hint_subset_auc'] = {'n': len(d), **{k: EV.auc(d.label, d[v]) for k, v in arms.items()}}
    print('== HINT-readable fresh trials', {k: round(v, 3) for k, v in res['fresh_hint_subset_auc'].items()})

    # the fold fix: row folds vs trial folds, five fold seeds each, on the lists as committed before the review
    s = pd.read_csv(PRED / 'fold_seeds.csv.gz')
    per = []
    for (scheme, seed, setname), g in s.groupby(['scheme', 'seed', 'set']):
        top, end = EV.auc(g.label, g.top_label), EV.auc(g.label, g.endpoint_label)
        per.append({'scheme': scheme, 'seed': int(seed), 'set': setname, 'top': top, 'endpoint': end, 'gap': end - top})
    res['fold_seeds'] = per
    print('== fold seeds (mean, sd over seeds)\n' + pd.DataFrame(per).groupby(['set', 'scheme'])[['top', 'endpoint', 'gap']]
          .agg(['mean', 'std']).round(4).to_string(), flush=True)

    os.makedirs(HERE / 'figdata', exist_ok=True)
    with open(HERE / 'figdata' / 'results.json', 'w') as f:
        json.dump(res, f, indent=1)
    print('written', HERE / 'figdata' / 'results.json')


if __name__ == '__main__':
    main()
