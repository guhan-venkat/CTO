"""Other learning algorithms, inputs and training sets for the registry model, for the paper's comparisons. Writes
predictions/learners.csv.gz: one row per scored trial and model, with one column per training set.

    logistic          logistic regression on the 78 fields and the out-of-fold text scores
    forest            a random forest on the same inputs
    text              one logistic regression on TF-IDF features of all the registry text, without fields or stacking
    phase_condition   the registry model's trees on the phase and the condition text only
    hint_inputs       the same trees on what HINT is given: the phase, criteria, drugs and diseases
    trees             the registry model itself, which must match registry.csv.gz

    python writeups/primary_endpoint/learners.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \\
        --cto_path cto/ --records <as in RUNS.md> --snapshot_records snapshot_fresh.jsonl --work_dir learners/

The training sets are endpoint (the trials with an endpoint label), top (TOP's own trials), extended_top (these and the
CTO trials outside TOP, with the estimate of TOP's label) and cto (the same trials with CTO's label). For the trees
also pooled and pooled_x5 (extended TOP with the endpoint label in place of its own for the endpoint trials, at weight
1 and 5), the same trials with only the weight changed (extended_top_w1, extended_top_w5, and extended_top_no_p_w1 with
labels estimated without p-values) or only the label (pooled_same_weight). cto is CTO's 0/1 label, its probability
above 0.5; cto_prob is the probability itself, as a soft label, and cto_075 the probability above 0.75, the cut in
CTO's notebook. Both are also trained on the endpoint trials alone (_same5801), and cto_posted and cto_prob_posted have
the endpoint label in place of CTO's for the endpoint trials; in the _light versions every other trial counts a quarter
(and in extended_top_flat no trial does), and the _completed versions keep only trials that were completed. cto_notebook
is the label that CTO's notebook trains on: failure for stopped trials, success for the others with a posted primary
p-value of any size, and the cut at 0.75 for the rest. In pooled_outside only the endpoint trials outside TOP get their
endpoint label, and TOP's own trials keep TOP's. The two relabeled sets, pooled and cto_prob_posted, are also given to
the other algorithms. Six sets hold trials that started
in 2014 or later: endpoint_later (the endpoint trials and the development set, 9,072 trials), extended_top_later_same,
cto_later_same and cto_prob_later_same (the same 9,072 with the estimated label, CTO's label and its probability),
extended_top_later (extended TOP and every later CTO trial with a record) and cto_prob_later (CTO's probability on all
of these). The later sets hold no fresh trial, none of TOP's test trials and none of the completed human-labeled trials
without an endpoint label, and development trials get no score from them. The settings were fixed before the first run
and not tuned. With --snapshot_records the fresh trials are also scored from their October 2024 records (records =
october2024). One file per task is kept in --work_dir, so a rerun continues where it stopped.
"""
import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import registry_features as RF  # noqa: E402
import registry_model as RM  # noqa: E402

TRIALS = ROOT / 'primary_endpoint' / 'trials'
LISTS = {'fresh': 'endpoint_fresh', 'dev': 'endpoint_dev', 'human': 'human_labeled'}
ARMS = ['endpoint', 'top', 'extended_top', 'cto']
CTO_ARMS = ['cto_prob', 'cto_075']
LATER_ARMS = ['endpoint_later', 'extended_top_later_same', 'cto_later_same', 'extended_top_later', 'cto_prob_later_same',
              'cto_prob_later']
RELABELED = ['pooled', 'cto_prob_posted']  # also for the other algorithms
MORE_ARMS = [*RELABELED, 'pooled_x5', 'pooled_same_weight', 'extended_top_w1', 'extended_top_w5', 'extended_top_no_p_w1',
             'cto_prob_same5801', 'cto_075_same5801', 'cto_posted', 'cto_prob_light', 'cto_prob_posted_light',
             'extended_top_flat', 'cto_prob_completed', 'cto_075_completed', 'cto_notebook', 'pooled_outside', *LATER_ARMS]
TASKS = ([(k, a) for k in ['learners', 'text'] for a in ARMS + CTO_ARMS + RELABELED]
         + [('phase_condition', 'endpoint'), ('hint_inputs', 'endpoint'), ('hint_inputs', 'top')]
         + [('trees', a) for a in MORE_ARMS if a not in RELABELED])
D = {}  # the loaded data, shared with the forked workers


def inputs(rows, records, studies):
    """The registry model's fields and text channels for these rows."""
    X, channels = RF.structured(rows, records, studies), RF.text_channels(rows, records)
    top = rows.source.eq('top').values
    drug_disease = (channels['drug'] + ' || ' + channels['cond']).values
    criteria = rows.hint_criteria.astype(object).where(rows.hint_criteria.notna(), '')
    channels['hint_criteria'] = pd.Series(np.where(top, criteria, channels['criteria']), index=rows.index)
    channels['hint_drugdis'] = pd.Series(np.where(top, rows.hint_drugdis, drug_disease), index=rows.index)
    return X, channels


def later_rows(top, votes, records, top_ids):
    """CTO trials that started in 2014 or later, labeled and weighted like the earlier ones outside TOP."""
    fresh, dev, human = (pd.read_csv(TRIALS / f'{f}.csv') for f in LISTS.values())
    held_out = set(fresh.nct_id) | set(human.nct_id[(human.completed == 1) & human.label.isna()])
    v = votes[(votes.start_date >= RM.POOL_BEFORE) & votes.nct_id.isin(set(records.index) - held_out)
              & (~votes.nct_id.isin(top_ids) | votes.nct_id.isin(dev.nct_id))].reset_index(drop=True)
    out = pd.DataFrame({'nct_id': v.nct_id, 'phase': v.cto_phase.map(RM.PHASE_NAME), 'y': RM.soft_labels(top, votes, v),
                        'weight': RM.POOL_WEIGHT, 'source': 'later', 'hint_criteria': np.nan, 'hint_drugdis': np.nan})
    return out.assign(y_cto=RM.cto_label(votes, out.nct_id, out.phase))


def load(args):
    """Training rows, then the scored trials with their current records, then the fresh trials with those of 2024."""
    studies = RF.load_studies(args.data_path)
    top = RM.load_top(args.hint_path)
    top_ids = set(top.nct_id) | RM.top_test_ids(args.hint_path)
    votes = RM.cto_votes(args.cto_path, studies, args.cto_pattern)
    records = RF.load_records(args.records)
    train = pd.concat([RM.training_rows(top, votes, set(records.index), top_ids),
                       later_rows(top, votes, records, top_ids)], ignore_index=True)
    score = pd.concat([pd.read_csv(TRIALS / f'{f}.csv')[['nct_id', 'phase']].assign(list=k) for k, f in LISTS.items()],
                      ignore_index=True).assign(records='current')

    def as_rows(d):
        return d[['nct_id', 'phase']].assign(y=np.nan, y_cto=np.nan, weight=1.0, source='score', hint_criteria=np.nan,
                                             hint_drugdis=np.nan)[train.columns]
    parts = [(pd.concat([train, as_rows(score)], ignore_index=True), records)]
    if args.snapshot_records:
        then = score[score.list == 'fresh'].assign(records='october2024')
        parts.append((as_rows(then).reset_index(drop=True), RF.load_records([args.snapshot_records, *args.records])))
        score = pd.concat([score, then], ignore_index=True)
    blocks = [inputs(rows, rec, studies) for rows, rec in parts]
    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    label = pd.read_csv(TRIALS / 'endpoint_train.csv').drop_duplicates('nct_id').set_index('nct_id').label
    scored, late = rows.source.eq('score').values, rows.source.eq('later').values
    is_train, first = ~scored & ~late, ~rows.nct_id.duplicated().values
    y_end, y_cto, one = label.reindex(rows.nct_id).to_numpy(float), rows.y_cto.to_numpy(float), np.ones(len(rows))
    relabeled = is_train & ~np.isnan(y_end)
    p_cto, cto_075 = (RM.cto_label(votes, rows.nct_id, rows.phase, cut) for cut in (None, 0.75))
    has_cto = is_train & ~np.isnan(y_cto)
    status = studies.drop_duplicates('nct_id').set_index('nct_id').overall_status.str.upper().reindex(rows.nct_id)
    completed, stopped = status.eq('COMPLETED').values, status.isin(['TERMINATED', 'WITHDRAWN', 'SUSPENDED']).values
    has_p = votes.drop_duplicates('nct_id').set_index('nct_id').pvalues.reindex(rows.nct_id).ge(0).values  # -1 is no vote
    notebook = np.where(np.isnan(cto_075), np.nan, np.where(stopped, 0.0, np.where(has_p, 1.0, cto_075)))
    curated = rows.source.eq('top').values
    no_votes = RM.training_rows(top, votes, set(records.index), top_ids, ['pvalues'])  # labels estimated without p-values
    y_no_votes = np.r_[no_votes.y.values, np.full(len(rows) - len(no_votes), np.nan)]
    up = {k: np.where(relabeled, k, rows.weight) for k in (1.0, 5.0)}  # the endpoint trials at this weight
    light = np.where(relabeled, 1.0, RM.POOL_WEIGHT)  # every other trial counts a quarter
    dev = pd.read_csv(TRIALS / 'endpoint_dev.csv').set_index(['nct_id', 'phase']).label
    y_dev = dev.reindex(pd.MultiIndex.from_frame(rows[['nct_id', 'phase']])).to_numpy(float)
    endpoint = is_train & first & ~np.isnan(y_end)
    same = endpoint | (late & ~np.isnan(y_dev))
    D.update(X=pd.concat([b[0] for b in blocks], ignore_index=True), score=score, ids=rows.nct_id.values, scored=scored,
             is_train=is_train, y_no_votes=y_no_votes,
             channels={k: pd.concat([b[1][k] for b in blocks], ignore_index=True) for k in blocks[0][1]},
             arms={'endpoint': (y_end, one, endpoint),
                   'top': (rows.y.values, one, rows.source.eq('top').values),
                   'extended_top': (rows.y.values, rows.weight.values, is_train),
                   'cto': (y_cto, one, has_cto),
                   'cto_prob': (p_cto, one, has_cto),
                   'cto_075': (cto_075, one, has_cto),
                   'cto_prob_same5801': (p_cto, one, endpoint & has_cto),
                   'cto_075_same5801': (cto_075, one, endpoint & has_cto),
                   'cto_posted': (np.where(relabeled, y_end, y_cto), one, has_cto),
                   'cto_prob_posted': (np.where(relabeled, y_end, p_cto), one, has_cto),
                   'cto_prob_light': (p_cto, light, has_cto),
                   'cto_prob_posted_light': (np.where(relabeled, y_end, p_cto), light, has_cto),
                   'cto_prob_completed': (p_cto, one, has_cto & completed),
                   'cto_075_completed': (cto_075, one, has_cto & completed),
                   'cto_notebook': (notebook, one, has_cto),
                   'pooled_outside': (np.where(relabeled & ~curated, y_end, rows.y), up[1.0], is_train),
                   'pooled': (np.where(relabeled, y_end, rows.y), up[1.0], is_train),
                   'pooled_x5': (np.where(relabeled, y_end, rows.y), up[5.0], is_train),
                   'pooled_same_weight': (np.where(relabeled, y_end, rows.y), rows.weight.values, is_train),
                   'extended_top_w1': (rows.y.values, up[1.0], is_train),
                   'extended_top_w5': (rows.y.values, up[5.0], is_train),
                   'extended_top_flat': (rows.y.values, one, is_train),
                   'extended_top_no_p_w1': (y_no_votes, up[1.0], is_train),
                   'endpoint_later': (np.where(late, y_dev, y_end), one, same),
                   'extended_top_later_same': (rows.y.values, one, same),
                   'cto_later_same': (y_cto, one, same & ~np.isnan(y_cto)),
                   'cto_prob_later_same': (p_cto, one, same & ~np.isnan(y_cto)),
                   'cto_prob_later': (p_cto, one, (is_train | late) & ~np.isnan(y_cto)),
                   'extended_top_later': (rows.y.values, rows.weight.values, is_train | late)})


def features(y, weight, rows, only=None):
    """The fields and the out-of-fold text scores; with only, the phase and these text channels."""
    channels = {k: v for k, v in D['channels'].items() if only is None or k in only}
    X = D['X'] if only is None else D['X'][['phase']]
    return pd.concat([X, RM.text_scores(channels, y, weight, rows, D['scored'], D['ids']).set_index(X.index)], axis=1)


def fit(kind, arm):
    y, weight, rows = D['arms'][arm]
    scored = D['scored']
    if kind in ('phase_condition', 'hint_inputs', 'trees'):
        only = {'phase_condition': ['cond'], 'hint_inputs': ['hint_criteria', 'hint_drugdis'], 'trees': None}[kind]
        return {kind: RM.hgb_predict(features(y, weight, rows, only), y, weight, rows, scored)}
    i, hard, w = RM._expand(np.where(rows)[0], y, weight)  # a probability label enters as a success and a failure
    if kind == 'text':
        t = pd.concat([v.fillna('') for k, v in D['channels'].items() if not k.startswith('hint_')], axis=1)
        t = t.agg(' '.join, axis=1).values
        vec = TfidfVectorizer(**RM.TFIDF)
        A = vec.fit_transform(t[np.where(rows)[0]])
        model = LogisticRegression(C=1.0, max_iter=3000).fit(sparse.vstack([A, A]), hard, sample_weight=w)
        return {kind: model.predict_proba(vec.transform(t[scored]))[:, 1]}
    X = features(y, weight, rows)
    Z = X.apply(lambda c: c if c.dtype.kind in 'fiub' else c.astype('category').cat.codes.where(c.notna())).astype(float)
    logistic = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=5000))
    forest = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                           RandomForestClassifier(500, min_samples_leaf=5, random_state=0, n_jobs=4))
    return {'trees': RM.hgb_predict(X, y, weight, rows, scored),
            'logistic': logistic.fit(Z.iloc[i], hard, logisticregression__sample_weight=w)
            .predict_proba(Z[scored])[:, 1],
            'forest': forest.fit(Z.iloc[i], hard, randomforestclassifier__sample_weight=w).predict_proba(Z[scored])[:, 1]}


def task(kind, arm, folder):
    out = pd.concat([D['score'].assign(model=k, **{arm: p}) for k, p in fit(kind, arm).items()])
    if arm in LATER_ARMS:
        out = out[~out.nct_id.isin(pd.read_csv(TRIALS / 'endpoint_dev.csv').nct_id)]
    out.to_csv(folder / f'{kind}-{arm}.part', index=False, float_format='%.6g')
    os.rename(folder / f'{kind}-{arm}.part', folder / f'{kind}-{arm}.csv')
    return kind, arm


def collect(folder):
    """One row per scored trial and model, one column per training set."""
    key = ['nct_id', 'phase', 'list', 'records', 'model']
    parts = [pd.concat([pd.read_csv(p).set_index(key) for p in folder.glob(f'*-{a}.csv')]) for a in ARMS + CTO_ARMS + MORE_ARMS]
    return pd.concat(parts, axis=1).reset_index().sort_values(['model', 'records', 'list', 'nct_id', 'phase'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--cto_path', required=True)
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', required=True)
    parser.add_argument('--snapshot_records', help="snapshot_records.py's output")
    parser.add_argument('--work_dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(k, a) for k, a in TASKS if not (args.work_dir / f'{k}-{a}.csv').exists()]
    if tasks:
        load(args)
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context('fork')) as pool:
            for f in as_completed([pool.submit(task, k, a, args.work_dir) for k, a in tasks]):
                print('done', *f.result(), flush=True)
    collect(args.work_dir).to_csv(HERE / 'predictions' / 'learners.csv.gz', index=False, float_format='%.6g')


if __name__ == '__main__':
    main()
