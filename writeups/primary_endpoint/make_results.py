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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import evaluate_endpoint as EV  # noqa: E402

PRED, TRIALS = HERE / 'predictions', ROOT / 'primary_endpoint' / 'trials'
ARMS = ['endpoint', 'top', 'extended_top', 'cto', 'pooled', 'pooled_x5', 'endpoint_later', 'extended_top_later_same',
        'cto_later_same', 'extended_top_later', 'pooled_same_weight', 'extended_top_w1', 'extended_top_w5',
        'extended_top_no_p_w1', 'cto_prob', 'cto_075', 'cto_prob_same5801', 'cto_075_same5801', 'cto_posted',
        'cto_prob_posted', 'cto_prob_later_same', 'cto_prob_light', 'cto_prob_posted_light',
        'cto_prob_later', 'extended_top_flat', 'cto_prob_completed', 'cto_075_completed', 'cto_notebook',
        'pooled_outside']  # the training sets in learners.csv.gz
CROSS = ['top_label', 'cto_label', 'endpoint_label', 'trees_top', 'trees_cto_prob', 'trees_cto_075', 'trees_pooled',
         'trees_cto_prob_posted']  # the registry models scored on every kind of label
PROBS = ['top_label', 'cto_label', 'trees_cto_prob', 'endpoint_label', 'top_label_no_pool', 'trees_pooled']  # calibration
LEARNERS = ['trees', 'logistic', 'forest', 'text']
COLS = ['model', 'baseline', 'phase', 'n', 'auc_model', 'auc_baseline', 'delta', 'ci_low', 'ci_high']


def seed_mean(path, prefix):
    """Per-seed predictions (arm, seed, nct_id, phase, prob) averaged over seeds, one column per arm."""
    d = pd.read_csv(path)
    m = d.groupby(['arm', 'nct_id', 'phase']).prob.mean().unstack('arm')
    return m.rename(columns=lambda a: f'{prefix}_{a}').reset_index()


def learner_columns(path):
    """learners.csv.gz with one column per model, training set and records: trees_top, trees_top_oct2024, ..."""
    d = pd.read_csv(path)
    d['suffix'] = d.records.map({'current': '', 'october2024': '_oct2024'})
    parts = []
    for (model, suffix), g in d.groupby(['model', 'suffix']):
        g = g.drop_duplicates(['nct_id', 'phase']).set_index(['nct_id', 'phase'])[[a for a in ARMS if a in g]]
        parts.append(g.dropna(axis=1, how='all').rename(columns=lambda a: f'{model}_{a}{suffix}'))
    return pd.concat(parts, axis=1).reset_index()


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
    # the models against the published outcome and, on the same trials, against the endpoint label; the third sample was
    # added after the first two had been scored
    out['models'] = []
    for sample, e in [('all', d), ('test set', d[d.set == 'fresh']), ('first 100', d[d['sample'] < 3]),
                      ('added 120', d[d['sample'] == 3])]:
        for target, y in [('published', e.read.astype(int)), ('endpoint label', e.label)]:
            for b, m in [*((b, 'endpoint_label') for b in ['top_label', 'cto_label', 'trees_cto_prob', 'trees_pooled',
                                                           'top_label_no_pool']),
                         ('top_label', 'trees_pooled'), ('trees_cto_prob', 'trees_cto_prob_posted'),
                         ('top_label_no_pool', 'trees_pooled'),
                         ('top_label', 'trees_extended_top_w1'), ('trees_extended_top_w1', 'trees_pooled')]:
                rows = EV.compare(e.assign(label=y)[['nct_id', 'phase', 'label', b, m]], b, m)
                out['models'] += [{'sample': sample, 'target': target, **r} for r in rows if r['phase'] in ('all', 'within')]
    return out


def snapshot_groups():
    """The fresh trials scored from their records in the October 2024 snapshot: those whose results were not yet posted,
    and of these the ones whose primary completion came later, both in the snapshot and in today's record."""
    dates = pd.read_csv(PRED / 'snapshot_dates.csv')
    before = dates[dates.results_first_posted_date.isna()]
    now = pd.read_csv(PRED / 'trial_facts.csv.gz').drop_duplicates('nct_id').set_index('nct_id').primary_completion
    running = before[(before.primary_completion_date > '2024-10-24')
                     & (now.reindex(before.nct_id).values > '2024-10-24')]
    return set(before.nct_id), set(running.nct_id)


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
    # subsets of 63% of the trials without replacement, as many distinct trials as a bootstrap sample has
    sub = r[r.kind.isin(['subset', 'subsetall'])].pivot_table(index=['set', 'k'], columns='arm', values=['within', 'all'])
    out = {'mean_auc': {f'{s} {k}': v for (s, k), v in small.to_dict('index').items()}, 'both_sources': [],
           'subset_gain': {f'{s} {p}': float((g[p]['endpoint'] - g[p]['top_style']).mean())
                           for s, g in sub.groupby(level='set') for p in ['within', 'all']}}
    sets = {'fresh': 'fresh_endpoint', 'dev': 'dev_endpoint', 'fresh_oct2024': 'learners_fresh_oct2024',
            'fresh_oct2024_running': 'learners_fresh_oct2024_running',
            'human_completed_no_endpoint_label': 'learners_human_completed_no_endpoint_label',
            **{k: f'learners_{k}' for k in ('fresh_randomized_superiority', 'fresh_oct2024_randomized_superiority')}}
    for (name, key), pairs, (new, arm) in itertools.product(sets.items(), ['within', 'all'], [
            ('endpoint', 'top_style'), ('endpoint', 'top'), ('endpoint', 'cto'), ('endpoint', 'novote_same'),
            ('pooled', 'top_style'), ('pooled', 'extended_top_w1'), ('endpoint', 'pooled'),
            ('endpoint', 'extended_top_w1'), ('endpoint', 'cto_prob'), ('endpoint', 'cto_075'), ('endpoint', 'cto_prob_posted'),
            ('cto_prob_posted', 'cto_prob'), ('pooled', 'top'), ('pooled', 'cto_prob'), ('top', 'cto'), ('top', 'cto_prob'), ('top', 'cto_075'), ('top_style', 'cto_prob')]):
        p = r[(r.set == name) & r.kind.str.startswith('boot')].pivot_table(index='k', columns='arm', values=pairs)
        if new not in p or arm not in p or (arm == 'novote_same' and name not in ('fresh', 'dev')):
            continue
        if name.endswith('superiority') and new != 'endpoint':  # only posted results against each benchmark there
            continue
        change = (p[new] - p[arm]).dropna()
        end = '_oct2024' if 'oct2024' in name else ''
        if new == 'endpoint' and arm in ('top_style', 'cto', 'top', 'novote_same') and not key.startswith('learners'):
            model, baseline = {'top_style': ('endpoint_label', 'top_label'), 'cto': ('endpoint_label', 'cto_label'),
                               'top': ('endpoint_label', 'top_label_no_pool'),
                               'novote_same': ('endpoint_label_same5801', 'top_label_no_pvotes_same5801')}[arm]
        else:
            model, baseline = (f"trees_{'extended_top' if a == 'top_style' else a}{end}" for a in (new, arm))
            key = f'learners_{name}'
        row = next(x for x in res[key] if (x['model'], x['baseline'], x['phase']) == (model, baseline, pairs))
        sd_test, sd_train = (row['ci_high'] - row['ci_low']) / (2 * 1.96), float(change.std())
        half = 1.96 * np.hypot(sd_test, sd_train)
        out['both_sources'].append({'set': name, 'pairs': pairs, 'model': model, 'baseline': baseline,
                                    'refits': len(change), 'sd_test': sd_test, 'sd_train': sd_train,
                                    'mean_over_refits': float(change.mean()),
                                    'refits_at_or_below_0': int((change <= 0).sum()),
                                    'delta': row['delta'], 'ci_low': row['delta'] - half,
                                    'ci_high': row['delta'] + half})
    return out


def brier_difference(d, model, baseline, resamples=2000, seed=0):
    """Brier score of the model minus that of the baseline, with a paired bootstrap interval over the scored trials."""
    change = ((d[model] - d.label) ** 2 - (d[baseline] - d.label) ** 2).values
    rng = np.random.default_rng(seed)
    boot = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(resamples)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return {'delta': float(change.mean()), 'ci_low': float(low), 'ci_high': float(high)}


def calibration(y, p):
    """Slope and intercept of a logistic regression of the label on the log-odds of the prediction."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(p / (1 - p)).reshape(-1, 1), np.asarray(y))
    return {'slope': float(fit.coef_[0, 0]), 'intercept': float(fit.intercept_[0])}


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
    d['randomized_superiority'] = d.label.where(d.allocation.eq('RANDOMIZED') & (d.analysis_groups >= 2)
                                                & d.analysis_type.isin(SUPERIORITY))
    return d


STRICTER = ['below_025', 'divided_alpha', 'label_all_primary', 'one_analysis', 'completed_only', 'randomized_superiority']
SUPERIORITY = ['SUPERIORITY', 'SUPERIORITY_OR_OTHER', 'SUPERIORITY_OR_OTHER_LEGACY']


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
    before, running = snapshot_groups()
    then = [('top_label_oct2024', 'endpoint_label_oct2024'), ('cto_label_oct2024', 'endpoint_label_oct2024'),
            ('top_label_no_pvotes_same5801_oct2024', 'endpoint_label_oct2024'), ('top_label', 'endpoint_label'),
            ('cto_label', 'endpoint_label'), ('top_label', 'top_label_oct2024'),
            ('endpoint_label', 'endpoint_label_oct2024'), ('cto_label', 'cto_label_oct2024')]
    jobs += [('fresh_oct2024', fresh, 'label', then, before),
             ('fresh_oct2024_running', fresh, 'label', then, running),
             ('fresh_oct2024_completed_only', fresh, 'completed_only', then[:2], before),
             ('fresh_oct2024_randomized_superiority', fresh, 'randomized_superiority', then[:2], before),
             ('fresh_oct2024_hint', fresh, 'label', [('hint_endpoint', 'endpoint_label_oct2024')],
              before & set(fresh.nct_id[fresh.hint_readable == 1]))]
    jobs += [('dev_cto_label', dev, 'cto_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label'),
                                                  ('top_label', 'cto_label')], None),
             ('human_all', human, 'human_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label')],
              None),
             ('human_completed', human, 'human_label', [('top_label', 'endpoint_label'),
                                                        ('cto_label', 'endpoint_label')], completed),
             ('human_completed_no_endpoint_label', human, 'human_label',
              [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label'), ('top_label', 'top_label_same5801'),
               ('top_label_same5801', 'endpoint_label_same5801'), ('top_label_no_pool', 'endpoint_label'),
               ('top_label_no_pvotes', 'top_label'), ('top_label_no_pvotes', 'top_label_no_pvotes_same5801'),
               ('top_label_no_pvotes', 'top_label_same5801'), ('top_label_no_pvotes', 'endpoint_label_same5801'),
               ('endpoint_on_pool_same5801', 'endpoint_label_same5801'),
               ('top_label_same1758', 'endpoint_label_same1758'),
               ('top_label_no_pvotes_same5801', 'endpoint_label_same5801'), ('cto_label', 'cto_label_same5801'),
               ('top_label_no_pvotes', 'top_label_no_pvotes_completed'), ('top_label', 'top_label_completed'),
               ('endpoint_on_top_same5801', 'endpoint_label_same5801')], unlabeled)]
    # the same comparisons for the other learning algorithms (learners.py); trees is the registry model itself
    for key, lst, label, trials, end in [
            ('fresh', fresh, 'label', None, ''), ('dev', dev, 'label', None, ''),
            ('fresh_oct2024', fresh, 'label', before, '_oct2024'),
            ('fresh_oct2024_running', fresh, 'label', running, '_oct2024'),
            ('human_completed_no_endpoint_label', human, 'human_label', unlabeled, '')]:
        jobs.append((f'learners_{key}', lst, label, [(f'{m}_{a}{end}', f'{m}_endpoint{end}') for m in LEARNERS
                                                     for a in [*ARMS[1:4], 'cto_prob', 'cto_075']] + [
            (f'phase_condition_endpoint{end}', f'trees_endpoint{end}'), *[(f'phase_condition_endpoint{end}', f'trees_{a}{end}') for a in ['cto', 'cto_prob']],
            (f'hint_inputs_top{end}', f'hint_inputs_endpoint{end}'),
            *[(f'trees_{a}{end}', f'trees_{b}{end}') for a, b in [
                ('extended_top', 'pooled'), ('extended_top', 'pooled_x5'), ('pooled', 'endpoint'),
                ('pooled_x5', 'endpoint'), ('extended_top', 'extended_top_w1'), ('extended_top_w1', 'pooled'),
                ('extended_top', 'pooled_same_weight'), ('pooled_same_weight', 'pooled'),
                ('extended_top', 'extended_top_w5'), ('extended_top_w5', 'pooled_x5'),
                ('extended_top_no_p_w1', 'pooled'), ('extended_top_w1', 'endpoint'),
                # CTO's probability, its two cuts, and the posted results in place of its labels
                ('cto', 'cto_prob'), ('cto', 'cto_075'), ('cto_075', 'cto_prob'), ('cto', 'top'), ('cto_prob', 'top'),
                ('cto_075', 'top'), ('cto_prob', 'extended_top'), ('cto_prob', 'extended_top_w1'), ('cto', 'cto_posted'),
                ('cto_prob', 'cto_prob_posted'), ('cto_posted', 'endpoint'), ('cto_prob_posted', 'endpoint'),
                ('cto_prob', 'cto_prob_same5801'), ('cto_prob_same5801', 'endpoint'),
                ('cto_075_same5801', 'endpoint'), ('cto_prob', 'cto_prob_light'), ('cto_prob_light', 'cto_prob_posted_light'),
                ('cto_prob_light', 'endpoint'), ('cto_prob_posted_light', 'endpoint'),
                ('extended_top', 'extended_top_flat'), ('extended_top_flat', 'endpoint'), ('cto_prob', 'extended_top_flat'),
                # the relabeled sets against the benchmarks, and CTO without the trials that did not finish
                ('top', 'pooled'), ('cto_prob', 'pooled'), ('cto_prob', 'cto_prob_posted_light'),
                ('cto_prob', 'cto_prob_completed'), ('cto_prob_completed', 'endpoint'), ('cto_075_completed', 'endpoint'),
                # CTO's label as its notebook builds it, and posted results outside TOP only
                ('cto_prob', 'cto_notebook'), ('cto_notebook', 'endpoint'), ('extended_top', 'pooled_outside'),
                ('pooled_outside', 'pooled'), ('extended_top_w1', 'pooled_outside')]],
            *[(f'{m}_{a}{end}', f'{m}_{b}{end}') for m in LEARNERS[1:] for a, b in [
                ('extended_top', 'pooled'), ('cto_prob', 'cto_prob_posted'), ('pooled', 'endpoint')]],
            *([(f'trees_{a}', f'trees_{a}{end}') for a in ARMS[:4]] if end else
              [('top_label_no_pvotes', 'trees_pooled'), ('top_label_no_pvotes', 'trees_pooled_x5'),
               ('top_label_no_pvotes', 'trees_extended_top_no_p_w1'),
               ('trees_extended_top_no_p_w1', 'trees_extended_top_w1'),
               ('trees_extended_top_no_p_w1', 'top_label_no_pvotes_same5801'),
               ('trees_extended_top_w1', 'top_label_same5801'),
               ('top_label_no_pvotes_same5801', 'top_label_same5801')]),
            *([] if key == 'dev' else [(f'trees_extended_top{end}', f'trees_extended_top_later{end}')] + [
                (f'trees_{a}{end}', f'trees_endpoint_later{end}') for a in [
                    'endpoint', 'extended_top', 'extended_top_later_same', 'cto_later_same', 'extended_top_later',
                    'cto_prob_later_same']]
                + [(f'trees_cto_prob{end}', f'trees_cto_prob_later{end}'), (f'trees_cto_prob_later{end}', f'trees_endpoint{end}'),
                   (f'trees_cto_prob_later{end}', f'trees_endpoint_later{end}')]
                + ([] if end else [('top_label_same5801', 'trees_extended_top_later_same')]))], trials))
        if key in ('fresh', 'dev'):  # HINT's inputs on the trials that HINT can read
            jobs.append((f'learners_{key}_hint_subset', lst, label, [('hint_inputs_top', 'hint_inputs_endpoint'),
                                                                     ('hint_endpoint', 'hint_inputs_endpoint')],
                         set(lst.nct_id[lst.hint_readable == 1])))
    # the main comparisons on the randomized superiority trials
    for key, trials, end in [('fresh', None, ''), ('fresh_oct2024', before, '_oct2024')]:
        jobs.append((f'learners_{key}_randomized_superiority', fresh, 'randomized_superiority', [
            (f'trees_{a}{end}', f'trees_endpoint{end}') for a in ['extended_top', 'top', 'cto_prob']], trials))
    # every completed trial with a human label, with those that have a posted result, all of which are labeled success
    jobs.append(('learners_human_completed', human, 'human_label', [(f'trees_{a}', f'trees_{b}') for a, b in [
        ('extended_top', 'pooled'), ('extended_top', 'extended_top_w1'), ('extended_top_w1', 'pooled'),
        ('cto_prob', 'cto_prob_posted'), ('extended_top', 'endpoint'), ('top', 'endpoint'), ('cto_prob', 'endpoint'),
        ('top', 'pooled'), ('extended_top', 'pooled_outside'), ('pooled_outside', 'pooled')]], completed))
    # what posted results cost or add on all of CTO's human labels, stopped trials included
    jobs.append(('learners_human_all', human, 'human_label', [(f'trees_{a}', f'trees_{b}') for a, b in [
        ('extended_top', 'pooled'), ('extended_top', 'endpoint'), ('cto', 'extended_top'), ('cto', 'pooled'), ('top', 'pooled'),
        ('cto', 'cto_prob'), ('cto_prob', 'cto_prob_posted'), ('cto_prob', 'endpoint'), ('cto', 'cto_075'), ('cto', 'top')]], None))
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
    P = P.merge(learner_columns(PRED / 'learners.csv.gz'), on=['nct_id', 'phase'], how='outer', validate='1:1')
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
            for m in CROSS:
                cells.append(({'set': name, 'label': label, 'model': m, 'n': len(d),
                               'failures': int((d.label == 0).sum())},
                              pool.submit(auc_ci, d.label.values, d[m].values)))
        sets = {'fresh': labeled(P, fresh, 'label').merge(facts[['nct_id', 'sponsor']], on='nct_id'),
                'dev': labeled(P, dev, 'label').merge(facts[['nct_id', 'sponsor']], on='nct_id')}
        extra = {name: {'lowest_tenth': [pool.submit(lowest_tenth, d, 'endpoint_label', b, w)
                                         for b in ['top_label', 'cto_label', 'trees_cto_prob'] for w in [False, True]],
                        'sponsor_bootstrap': [pool.submit(sponsor_bootstrap, d, 'endpoint_label', 'top_label')]}
                 for name, d in sets.items()}
        # do p-values in the labels and keeping only the trials that have one add more together than apart, and is the
        # gain larger on the October 2024 records?
        steps = {'top_label': -1, 'top_label_no_pvotes_same5801': -1, 'top_label_no_pvotes': 1}
        then = {'endpoint_label_oct2024': 1, 'top_label_oct2024': -1, 'endpoint_label': -1, 'top_label': 1}
        before, running = snapshot_groups()
        unlabeled = set(human.nct_id[(human.completed == 1) & human.label.isna()])
        cells4 = {**sets, 'human': labeled(P, human, 'human_label', unlabeled).sort_values(['nct_id', 'phase'])}
        parts = {f'interaction {name} {end}': (cells4[name], {end: 1, **steps})
                 for name in cells4 for end in ['endpoint_label_same5801', 'top_label_same5801']}
        parts['gain on October 2024 records minus current'] = (sets['fresh'][sets['fresh'].nct_id.isin(before)], then)
        parts |= {f'archived minus current {a}': (sets['fresh'][sets['fresh'].nct_id.isin(before)],
                                                  {f'trees_{a}_oct2024': 1, f'trees_{a}': -1}) for a in [*ARMS[:4], 'cto_prob', 'pooled']}
        parts['archived minus current pooled minus extended_top'] = (
            sets['fresh'][sets['fresh'].nct_id.isin(before)], {'trees_pooled_oct2024': 1, 'trees_pooled': -1,
                                                               'trees_extended_top_oct2024': -1, 'trees_extended_top': 1})
        # only pairs of trials with the same phase and the same class of sponsor
        same = {k: d.assign(phase=d.phase + ' ' + facts.drop_duplicates('nct_id').set_index('nct_id').sponsor_class
                            .reindex(d.nct_id).fillna('none').values) for k, d in sets.items()}
        for name, d in same.items():
            parts[f'same phase and sponsor class {name}'] = d, {'endpoint_label': 1, 'top_label': -1}
            parts[f'same phase and sponsor class {name} endpoint'] = d, {'endpoint_label': 1}
            parts[f'same phase and sponsor class {name} extended_top'] = d, {'top_label': 1}
        # is the registry model's gain from posted results larger than a published model's, on the same trials?
        for name, lst in [('fresh', fresh), ('dev', dev)]:
            readable = sets[name][sets[name].nct_id.isin(lst.nct_id[lst.hint_readable == 1])]
            for m, d in [('hint', readable), ('spot', readable), ('biobert', sets[name])]:
                parts[f'registry gain minus {m} gain {name}'] = d, {
                    'endpoint_label': 1, 'top_label_no_pool': -1, f'{m}_endpoint': -1, f'{m}_top': 1}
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
            'phase_condition_auc': {'all': EV.auc(d.label, d.phase_condition_endpoint),
                                    'within': EV.auc(d.label, d.phase_condition_endpoint, d.phase.values)},
            'phase_only_auc_hint_subset': EV.auc(*(lambda h: (h.label, h.phase.map(rate)))(lst[lst.hint_readable == 1])),
            'within_phase_share_of_pairs': float(same_phase / ((d.label == 0).sum() * (d.label == 1).sum())),
            'brier': {m: float(((d[m] - d.label) ** 2).mean()) for m in PROBS},
            'brier_difference': {m: brier_difference(d, 'endpoint_label', m) for m in PROBS if m != 'endpoint_label'},
            'brier_constant': float(d.label.mean() * (1 - d.label.mean())), 'met': float(d.label.mean()),
            'calibration': {m: calibration(d.label, d[m]) for m in PROBS},
            'pr_auc': {m: float(average_precision_score(1 - d.label, 1 - d[m]))
                       for m in PROBS},
            'mean_prediction': {m: float(d[m].mean()) for m in PROBS}}
    dates = pd.read_csv(PRED / 'snapshot_dates.csv')
    for name, trials in [('fresh_oct2024', before), ('fresh_oct2024_running', running)]:
        lst = fresh[fresh.nct_id.isin(trials)]
        res['extra'][name] = {'phase_only_auc': EV.auc(lst.label, lst.phase.map(rate))}
    lst = cells4['human']
    res['extra']['human_completed_no_endpoint_label'] = {'phase_only_auc': EV.auc(lst.label, lst.phase.map(rate))}
    res['primary_outcomes_changed'] = float(1 - dates.same_primary_outcomes.mean())
    print('== fresh trials whose primary outcomes changed since the snapshot', res['primary_outcomes_changed'])
    res['refits'] = refit_summary(res)
    print('== refits', json.dumps(res['refits'], indent=1))
    lists = pd.concat([fresh.assign(set='fresh'), dev.assign(set='dev')])
    res['label_check'] = label_check(lists[['nct_id', 'phase', 'label', 'set']], human, P)
    read = pd.read_csv(HERE / 'label_check' / 'published_outcomes.csv').merge(lists, on='nct_id')
    read = read[read.overall.isin(['M', 'N'])]
    res['label_check']['phase_only_auc'] = EV.auc(read.overall.eq('M').astype(int), read.phase.map(rate))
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
