"""Every number in the note's tables, recomputed from the predictions in predictions/ and the trial lists in
primary_endpoint/trials/, with evaluate_endpoint.py's paired bootstrap (2,000 resamples). Writes figdata/results.json
(read by make_figs.py) and prints the tables. RUNS.md has the command behind each prediction column.

    python writeups/primary_endpoint/make_results.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import evaluate_endpoint as EV  # noqa: E402

PRED, TRIALS = HERE / 'predictions', ROOT / 'primary_endpoint' / 'trials'
COLS = ['model', 'baseline', 'phase', 'n', 'auc_model', 'auc_baseline', 'delta', 'ci_low', 'ci_high']


def seed_mean(path, prefix):
    """Per-seed predictions (arm, seed, nct_id, phase, prob) averaged over seeds, one column per arm."""
    if not path.exists():
        return None
    d = pd.read_csv(path)
    m = d.groupby(['arm', 'nct_id', 'phase']).prob.mean().unstack('arm')
    return m.rename(columns=lambda a: f'{prefix}_{a}').reset_index()


P = pd.read_csv(PRED / 'registry.csv.gz')
for extra in [seed_mean(PRED / 'hint.csv.gz', 'hint'), seed_mean(PRED / 'biobert.csv.gz', 'biobert')]:
    if extra is not None:
        P = P.merge(extra, on=['nct_id', 'phase'], how='left')
fresh, dev = pd.read_csv(TRIALS / 'endpoint_fresh.csv'), pd.read_csv(TRIALS / 'endpoint_dev.csv')
human = pd.read_csv(TRIALS / 'human_labeled.csv')
res = {}


def compare(key, lst, label, pairs, trials=None, show=('all', 'I', 'II', 'III')):
    d = P.merge(lst[['nct_id', 'phase', label]].dropna().rename(columns={label: 'label'}), on=['nct_id', 'phase'])
    if trials is not None:
        d = d[d.nct_id.isin(trials)]
    d['label'] = d.label.astype(int)
    rows = []
    for a, b in pairs:
        if a in d and b in d:
            rows += EV.compare(d, a, b)
    res[key] = rows
    if rows:
        t = pd.DataFrame(rows)[COLS]
        print(f'== {key}\n' + t[t.phase.isin(show)].round(3).to_string(index=False), flush=True)


same = [(f'top_label_{s}', f'endpoint_label_{s}') for s in ('same1758', 'same5801')]
checks = [('top_label_sanitize_all', 'endpoint_label_sanitize_all'), ('top_label_no_outcomes', 'endpoint_label_no_outcomes'),
          ('top_label', 'endpoint_label_first'), ('top_label_old', 'endpoint_label_old'), ('endpoint_label_old', 'endpoint_label')]
compare('fresh_endpoint', fresh, 'label', [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label'),
                                          ('top_label', 'cto_label'), ('cto_label_same5801', 'endpoint_label_same5801')]
        + same + checks + [('biobert_top', 'biobert_endpoint'), ('biobert_endpoint', 'endpoint_label')])
compare('fresh_label_superiority', fresh, 'label_superiority', [('top_label', 'endpoint_label_superiority'),
                                                                ('top_label', 'endpoint_label')])
compare('fresh_label_first', fresh, 'label_first', [('top_label', 'endpoint_label_first'), ('top_label', 'endpoint_label')])
readable = set(fresh.nct_id[fresh.hint_readable == 1])
compare('fresh_hint_subset', fresh, 'label', [('hint_endpoint', 'endpoint_label'), ('hint_top', 'endpoint_label'),
                                              ('hint_top', 'hint_endpoint'), ('top_label', 'endpoint_label'),
                                              ('biobert_top', 'biobert_endpoint'), ('biobert_endpoint', 'endpoint_label')],
        readable)
compare('dev_endpoint', dev, 'label', [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label')] + same + checks
        + [('biobert_top', 'biobert_endpoint')])
compare('dev_cto_label', dev, 'cto_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label'),
                                            ('top_label', 'cto_label')])
compare('human_all', human, 'human_label', [('endpoint_label', 'top_label'), ('endpoint_label', 'cto_label')])
completed = set(human.nct_id[human.completed == 1])
compare('human_completed', human, 'human_label', [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label')],
        completed)
# every completed human-labeled trial with an endpoint label is labeled success, so the clean check of the human
# failures uses the completed trials without one
unlabeled = set(human.nct_id[(human.completed == 1) & human.label.isna()])
compare('human_completed_no_endpoint_label', human, 'human_label',
        [('top_label', 'endpoint_label'), ('cto_label', 'endpoint_label')], unlabeled)


def auc_ci(y, p, resamples=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    boot = []
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boot.append(roc_auc_score(y[i], p[i]))
    return float(roc_auc_score(y, p)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# every registry model on every label (the cross table), with a 95% interval
cross = []
for name, lst, label, trials in [('fresh', fresh, 'label', None), ('dev', dev, 'label', None),
                                 ('dev', dev, 'cto_label', None), ('human', human, 'human_label', None),
                                 ('human completed', human, 'human_label', completed),
                                 ('human completed, no endpoint label', human, 'human_label', unlabeled)]:
    # the label goes in as y: CTO's label and the CTO-label model's predictions share the name cto_label
    d = P.merge(lst[['nct_id', 'phase', label]].dropna().rename(columns={label: 'y'}), on=['nct_id', 'phase'])
    if trials is not None:
        d = d[d.nct_id.isin(trials)]
    for m in ['top_label', 'cto_label', 'endpoint_label']:
        a, lo, hi = auc_ci(d.y.astype(int), d[m])
        cross.append({'set': name, 'label': label, 'model': m, 'n': len(d), 'failures': int((d.y == 0).sum()),
                      'auc': a, 'ci_low': lo, 'ci_high': hi})
res['cross'] = cross
c = pd.DataFrame(cross)
c['cell'] = c.auc.map('{:.3f}'.format) + ' [' + c.ci_low.map('{:.3f}'.format) + ', ' + c.ci_high.map('{:.3f}'.format) + ']'
print('== cross table\n' + c.pivot_table(index='model', columns=['set', 'label'], values='cell', aggfunc='first')
      .to_string(), flush=True)

# registry, HINT and BioBERT on the same HINT-readable fresh trials
arms = {'registry_top': 'top_label', 'registry_endpoint': 'endpoint_label', 'hint_top': 'hint_top',
        'hint_endpoint': 'hint_endpoint', 'biobert_top': 'biobert_top', 'biobert_endpoint': 'biobert_endpoint'}
d = P[P.nct_id.isin(readable)].merge(fresh[['nct_id', 'phase', 'label']], on=['nct_id', 'phase'])
have = {k: v for k, v in arms.items() if v in d}
d = d.dropna(subset=list(have.values()))
res['fresh_hint_subset_auc'] = {'n': len(d), **{k: float(roc_auc_score(d.label, d[v])) for k, v in have.items()}}
print('== HINT-readable fresh trials', {k: round(v, 3) for k, v in res['fresh_hint_subset_auc'].items()}, flush=True)

# the fold fix: row folds vs trial folds, five fold seeds each, on the lists as committed before the review
f = PRED / 'fold_seeds.csv.gz'
if f.exists():
    s = pd.read_csv(f)
    per = []
    for (scheme, seed, setname), g in s.groupby(['scheme', 'seed', 'set']):
        top, end = roc_auc_score(g.label, g.top_label), roc_auc_score(g.label, g.endpoint_label)
        per.append({'scheme': scheme, 'seed': int(seed), 'set': setname, 'top': top, 'endpoint': end, 'gap': end - top})
    per = pd.DataFrame(per)
    res['fold_seeds'] = per.to_dict('records')
    print('== fold seeds (mean, sd over seeds)\n' + per.groupby(['set', 'scheme'])[['top', 'endpoint', 'gap']]
          .agg(['mean', 'std']).round(4).to_string(), flush=True)

os.makedirs(HERE / 'figdata', exist_ok=True)
json.dump(res, open(HERE / 'figdata' / 'results.json', 'w'), indent=1)
print('written', HERE / 'figdata' / 'results.json')
