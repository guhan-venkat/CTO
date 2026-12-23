"""Registry model for trial outcome, trained on TOP's label, on the primary-endpoint label, or on CTO's label.

Features come from each trial's registration (registry_features.py): numeric fields, plus one score per free-text field
from a TF-IDF logistic regression fit out-of-fold on the training rows, with every row of a trial in the same fold.
Gradient-boosted trees (HistGradientBoostingClassifier, 5 seeds averaged) take both. The models share features and code
and differ in the training label (--arms):

- top_label: TOP's training and validation trials with TOP's label, plus CTO trials outside TOP that started before
  2014 with a soft label (weight 0.25). The soft label maps CTO's trial-level votes (status, p-values, results
  reported, adverse events, ...) to TOP's label; the map is fit on TOP's training and validation trials only, and votes
  about other trials or the market (linkage, stock price, news, more recent update) are left out.
- endpoint_label: the same trials, restricted to those with a primary-endpoint label (endpoint_labels.py), one row per
  trial. --endpoint_column picks a label variant (label_superiority, label_first).
- cto_label: the same rows as top_label, with CTO's released label (pred_proba above 0.5 in phase{1,2,3}_CTO_rf.csv)
  and weight 1; rows CTO did not label are left out.

--train_on puts every arm on the same trials, one row per trial and weight 1, so that only the label differs:
top_with_endpoint keeps TOP's training and validation trials that have an endpoint label; endpoint_trials keeps every
training trial with an endpoint label (TOP's label for TOP trials, the soft label for the others). Two
more arms there switch the label of one group at a time: endpoint_on_top uses the endpoint label for TOP's trials and
the soft label for the others, endpoint_on_pool TOP's label for TOP's trials and the endpoint label for the others.

TOP's test trials are never used, and a scored trial may not be a training trial. For TOP trials, two extra text fields
hold TOP's own inputs (its criteria text, and its drug, disease and ICD code strings); for every other trial they hold
the registry's criteria and its intervention and condition terms.

    python primary_endpoint/registry_model.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \\
        --cto_path cto/ --records records.jsonl --endpoint_labels primary_endpoint/trials/endpoint_train.csv \\
        --score primary_endpoint/trials/endpoint_fresh.csv --save_path predictions.csv

--records takes JSONL files of ClinicalTrials.gov v2 records; --fetch_records first adds any training or scored trial
that is missing from the first file. Every scored trial needs a record.
"""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import registry_features as RF

POOL_BEFORE = pd.Timestamp('2014-01-01')
POOL_WEIGHT = 0.25
HGB = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
TFIDF = dict(min_df=3, ngram_range=(1, 2), max_features=80000, sublinear_tf=True, stop_words='english',
             dtype=np.float32)

# CTO votes that describe the trial itself. Linkage, stock price, news and update_more_recent describe later trials
# or the market, and the hint_train columns and pred_proba carry TOP's label, so none of those are used.
TRIAL_LFS = ['status', 'results_reported', 'pvalues', 'sites', 'serious_ae', 'patient_drop', 'num_patients',
             'death_ae', 'amendments', 'all_ae', 'num_sponsors']
STATUSES = ['COMPLETED', 'TERMINATED', 'WITHDRAWN', 'SUSPENDED', 'ACTIVE_NOT_RECRUITING', 'UNKNOWN', 'RECRUITING']
WHY_STOPPED = {'accrual': r'accru|enrol|recruit', 'efficacy': r'efficacy|futil|benefit|endpoint',
               'safety': r'safety|toxic|adverse', 'business': r'business|sponsor|funding|strateg|commercial|portfolio',
               'other': '.'}
PHASE_NAME = {1: 'I', 2: 'II', 3: 'III'}
ARMS = ['top_label', 'endpoint_label', 'cto_label', 'endpoint_on_top', 'endpoint_on_pool']
TRAIN_ON = ['all', 'top_with_endpoint', 'endpoint_trials']


def _list(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else []
    except (ValueError, SyntaxError):
        return []


def load_top(hint_path):
    """TOP's training and validation rows, in TOP's file order."""
    parts = []
    for phase in ['I', 'II', 'III']:
        for split in ['train', 'valid']:
            d = pd.read_csv(f"{hint_path.rstrip('/')}/phase_{phase}_{split}.csv")
            parts.append(d.assign(phase=phase, split=split))
    top = pd.concat(parts, ignore_index=True).rename(columns={'nctid': 'nct_id'})
    drugs, diseases = top.drugs.map(_list), top.diseases.map(_list)
    icd = top.icdcodes.map(lambda s: [c for g in _list(s) for c in _list(g)])
    top['hint_drugdis'] = drugs.map(' ; '.join) + ' || ' + diseases.map(' ; '.join) + ' || ' + icd.map(' '.join)
    top['hint_criteria'] = top.criteria.fillna('')
    return top


def top_test_ids(hint_path):
    return set(pd.concat(pd.read_csv(f"{hint_path.rstrip('/')}/phase_{p}_test.csv", usecols=['nctid'])
                         for p in ['I', 'II', 'III']).nctid)


def cto_votes(cto_path, studies, pattern='phase{}_CTO_rf.csv'):
    """CTO's released votes per (trial, phase), with status, why-stopped and results-posted indicators."""
    cto = pd.concat([pd.read_csv(f"{cto_path.rstrip('/')}/{pattern.format(i)}").assign(cto_phase=i) for i in [1, 2, 3]])
    cto = cto.drop_duplicates(['nct_id', 'cto_phase'])
    e = cto.merge(studies[['nct_id', 'overall_status', 'why_stopped', 'results_first_submitted_date', 'start_date']],
                  on='nct_id', how='left')
    status = e.overall_status.fillna('').str.upper()
    for k in STATUSES:
        e[f'st_{k}'] = status.eq(k).astype(float)
    why = e.why_stopped.fillna('').str.lower()
    done = np.zeros(len(e), bool)
    for k, regex in WHY_STOPPED.items():
        hit = why.str.contains(regex) & (why != '') & ~done
        e[f'why_{k}'] = hit.astype(float)
        done |= hit.values
    e['has_results'] = e.results_first_submitted_date.notna().astype(float)
    return e


def vote_inputs(e):
    cols = TRIAL_LFS + [f'st_{k}' for k in STATUSES] + [f'why_{k}' for k in WHY_STOPPED] + ['has_results']
    X = e.reindex(columns=cols).astype(float)
    X['cto_phase'] = e.cto_phase.astype(float)
    return X


def soft_labels(top, votes, pool, seeds=3, drop_votes=()):
    """TOP-label probability for pool trials from their CTO votes, fit on TOP training and validation trials.
    drop_votes names inputs to leave out, such as pvalues, which carries the primary endpoint's p-value."""
    fit = (top[['nct_id', 'phase', 'label']].assign(cto_phase=top.phase.map({'I': 1, 'II': 2, 'III': 3}))
           .merge(votes, on=['nct_id', 'cto_phase']))
    X, y = vote_inputs(fit), fit.label.values.astype(float)
    unknown = sorted(set(drop_votes) - set(X.columns))
    if unknown:
        raise ValueError(f'no such vote: {", ".join(unknown)}')
    X = X.drop(columns=list(drop_votes))
    X = X.loc[:, X.notna().any()]  # skip votes the CTO files lack, such as amendments in newer pipeline runs
    models = [HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                             l2_regularization=1.0, random_state=s).fit(X, y) for s in range(seeds)]
    return np.mean([m.predict_proba(vote_inputs(pool)[X.columns])[:, 1] for m in models], 0)


def pool_votes(votes, record_ids, top_ids):
    """CTO trials outside TOP that started before 2014 and have a registry record, one row per CTO phase."""
    return votes[~votes.nct_id.isin(top_ids) & (votes.start_date < POOL_BEFORE)
                 & votes.nct_id.isin(record_ids)].reset_index(drop=True)


def cto_label(votes, nct_ids, phases, cut=0.5):
    """CTO's released label (1 if pred_proba > cut) for each (trial, phase I/II/III), NaN where CTO has none. With cut=None,
    the probability itself."""
    key = votes.drop_duplicates(['nct_id', 'cto_phase']).set_index(['nct_id', 'cto_phase']).pred_proba
    p = key.reindex(pd.MultiIndex.from_arrays([np.asarray(nct_ids), np.asarray(phases.map({'I': 1, 'II': 2, 'III': 3}))]))
    if cut is None:
        return p.to_numpy(float)
    return np.where(p.isna(), np.nan, (p > cut).astype(float)).astype(float)


def training_rows(top, votes, record_ids, top_ids, drop_votes=(), with_pool=True, only=None):
    """TOP training and validation rows, then the soft-labeled pool of earlier CTO trials outside TOP. y is TOP's
    label (soft for the pool), y_cto CTO's released label. with_pool=False leaves the pool out, and only keeps the rows
    of the trials in it."""
    pool = pool_votes(votes, record_ids, top_ids)
    top_rows = pd.DataFrame({'nct_id': top.nct_id, 'phase': top.phase, 'y': top.label.astype(float), 'weight': 1.0,
                             'source': 'top', 'hint_criteria': top.hint_criteria, 'hint_drugdis': top.hint_drugdis})
    pool_rows = pd.DataFrame({'nct_id': pool.nct_id, 'phase': pool.cto_phase.map(PHASE_NAME),
                              'y': soft_labels(top, votes, pool, drop_votes=drop_votes), 'weight': POOL_WEIGHT, 'source': 'pool',
                              'hint_criteria': np.nan, 'hint_drugdis': np.nan})
    rows = pd.concat([top_rows, pool_rows], ignore_index=True)
    if not with_pool:
        rows = rows[rows.source.eq('top')]
    if only is not None:
        rows = rows[rows.nct_id.isin(only)]
    rows = rows.reset_index(drop=True)
    rows['y_cto'] = cto_label(votes, rows.nct_id, rows.phase) if 'pred_proba' in votes else np.nan
    return rows


def _expand(idx, soft, weight):
    """A soft label as two weighted hard rows."""
    idx = np.asarray(idx)
    return (np.r_[idx, idx], np.r_[np.ones(len(idx)), np.zeros(len(idx))],
            np.r_[weight[idx] * soft[idx], weight[idx] * (1 - soft[idx])])


def oof_folds(train_idx, groups, folds=5, seed=0):
    """Out-of-fold splits of the rows train_idx as (fit rows, held-out rows); every row of a trial (same entry in
    groups) is on the same side, so no trial's held-out score is fit on its own label."""
    train_idx = np.asarray(train_idx)
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [(train_idx[a], train_idx[b]) for a, b in splitter.split(train_idx, groups=np.asarray(groups)[train_idx])]


def _channel_scores(name, text, soft, weight, train_idx, score_idx, groups, folds=5, seed=0):
    t = text.fillna('').values
    s = np.full(len(soft), np.nan)

    def fit(rows):
        v = TfidfVectorizer(**TFIDF)
        _, y, w = _expand(rows, soft, weight)
        A = v.fit_transform(t[rows])
        return v, LogisticRegression(C=1.0, max_iter=3000).fit(sparse.vstack([A, A]), y, sample_weight=w)

    for fit_rows, held_rows in oof_folds(train_idx, groups, folds, seed):
        v, lr = fit(fit_rows)
        s[held_rows] = lr.decision_function(v.transform(t[held_rows]))
    if len(score_idx):
        v, lr = fit(train_idx)
        s[score_idx] = lr.decision_function(v.transform(t[score_idx]))
    return f'txt_{name}', s


def text_scores(channels, soft, weight, train_mask, score_mask, groups, n_jobs=1):
    """Out-of-fold scores for training rows (folds grouped by groups, the trial IDs) and full-fit scores for scored
    rows, one column per text field."""
    from joblib import Parallel, delayed
    train_idx = np.where(train_mask)[0]
    score_idx = np.where(score_mask & ~train_mask)[0]
    groups = np.asarray(groups)
    cols = Parallel(n_jobs=n_jobs)(delayed(_channel_scores)(k, v, soft, weight, train_idx, score_idx, groups)
                                   for k, v in channels.items())
    return pd.DataFrame(dict(cols))


def hgb_predict(X, soft, weight, train_mask, score_mask, seeds=5):
    rows, y, w = _expand(np.where(train_mask)[0], soft, weight)
    return np.mean([HistGradientBoostingClassifier(random_state=s, **HGB).fit(X.iloc[rows], y, sample_weight=w)
                    .predict_proba(X[score_mask])[:, 1] for s in range(seeds)], 0)


def arm_masks(rows, y_end, arms, train_on='all'):
    """Training label, weight and row mask of each arm over rows (training rows, then scored rows)."""
    is_train = rows.source.isin(['top', 'pool']).values
    first = ~rows.nct_id.duplicated().values
    with_endpoint = is_train & ~np.isnan(y_end) & first
    y_top, w_top = rows.y.values, rows.weight.values
    y_cto = rows.y_cto.values.astype(float) if 'y_cto' in rows else np.full(len(rows), np.nan)
    ones, from_top = np.ones(len(rows)), rows.source.eq('top').values
    if train_on == 'all':
        spec = {'top_label': (y_top, w_top, is_train), 'endpoint_label': (y_end, ones, with_endpoint),
                'cto_label': (y_cto, ones, is_train & ~np.isnan(y_cto))}
    else:
        same = with_endpoint & (from_top if train_on == 'top_with_endpoint' else True)
        spec = {'top_label': (y_top, ones, same), 'endpoint_label': (y_end, ones, same),
                'cto_label': (y_cto, ones, same & ~np.isnan(y_cto)),
                'endpoint_on_top': (np.where(from_top, y_end, y_top), ones, same),
                'endpoint_on_pool': (np.where(from_top, y_top, y_end), ones, same)}
    unknown = sorted(set(arms) - set(spec))
    if unknown:
        raise ValueError(f'{", ".join(unknown)} needs --train_on endpoint_trials')
    return {a: spec[a] for a in arms}


def predict(train, score, endpoint, records, studies, n_jobs=1, arms=('top_label', 'endpoint_label'), train_on='all',
            endpoint_column='label', sanitized=RF.SANITIZED, outcomes=True, hint_inputs=False):
    """Scores for the trials in score (nct_id, phase) from each arm's model, one column per arm. hint_inputs=True keeps
    only what HINT is given: the phase, and the text of the criteria, drugs and diseases."""
    missing = sorted(set(score.nct_id) - set(records.index))
    if missing:
        raise ValueError(f'{len(missing)} scored trials have no registry record (first: {", ".join(missing[:5])}); '
                         'fetch them with --fetch_records')
    overlap = sorted(set(score.nct_id) & set(train.nct_id))
    if overlap:
        raise ValueError(f'{len(overlap)} scored trials are also training trials (first: {", ".join(overlap[:5])})')
    no_record = (~train.nct_id.isin(records.index)).sum()
    if no_record:
        print(f'{no_record} training rows have no registry record and get empty registry features', flush=True)

    rows = pd.concat([train, score.assign(y=np.nan, y_cto=np.nan, weight=1.0, source='score', hint_criteria=np.nan,
                                          hint_drugdis=np.nan)[train.columns]], ignore_index=True)
    X = RF.structured(rows, records, studies, sanitized, outcomes)
    channels = RF.text_channels(rows, records, sanitized, outcomes)
    has_hint = rows.source.eq('top').values
    hint_criteria = rows.hint_criteria.fillna('').map(RF.sanitize if 'criteria' in sanitized else str)
    channels['hint_criteria'] = pd.Series(np.where(has_hint, hint_criteria, channels['criteria'].values),
                                          index=rows.index)
    channels['hint_drugdis'] = pd.Series(np.where(has_hint, rows.hint_drugdis,
                                                  (channels['drug'] + ' || ' + channels['cond']).values),
                                         index=rows.index)
    if hint_inputs:
        X, channels = X[['phase']], {k: channels[k] for k in ['hint_criteria', 'hint_drugdis']}

    is_score = rows.source.eq('score').values
    y_end = pd.to_numeric(endpoint.drop_duplicates('nct_id').set_index('nct_id')[endpoint_column]
                          .reindex(rows.nct_id), errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    spec = arm_masks(rows, y_end, arms, train_on)
    print(', '.join(f'{m.sum()} training rows for {a}' for a, (_, _, m) in spec.items()) + f', {is_score.sum()} to score',
          flush=True)

    out = score[['nct_id', 'phase']].reset_index(drop=True)
    groups = rows.nct_id.values
    for arm, (y, w, mask) in spec.items():
        T = text_scores(channels, y, w, mask, is_score, groups, n_jobs).set_index(X.index)
        out[arm] = hgb_predict(pd.concat([X, T], axis=1), y, w, mask, is_score)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True, help='data/ folder of the TOP repository')
    parser.add_argument('--data_path', required=True, help='CTTI (AACT) pipe-delimited tables')
    parser.add_argument('--cto_path', required=True, help='folder with the released phase{1,2,3}_CTO_rf.csv')
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv', help='file name of the CTO labels per phase')
    parser.add_argument('--records', nargs='+', required=True, help='JSONL files of ClinicalTrials.gov v2 records')
    parser.add_argument('--fetch_records', action='store_true', help='fetch missing records into the first file')
    parser.add_argument('--endpoint_labels', required=True, help='CSV with nct_id and label (endpoint_labels.py); '
                                                                 'labels of trials outside the training rows are unused')
    parser.add_argument('--endpoint_column', default='label', help='label column of --endpoint_labels to train on')
    parser.add_argument('--score', nargs='+', required=True, help='CSVs with nct_id and phase (I, II or III)')
    parser.add_argument('--arms', nargs='+', default=['top_label', 'endpoint_label'], choices=ARMS)
    parser.add_argument('--train_on', default='all', choices=TRAIN_ON,
                        help='all: each arm on its own training rows; the others: every arm on the same trials')
    parser.add_argument('--no_pool', action='store_true',
                        help="train on TOP's own trials only, without the earlier CTO trials outside TOP")
    parser.add_argument('--drop_votes', nargs='+', default=[], metavar='VOTE',
                        help='CTO votes the soft label of the pool trials must not use, such as pvalues')
    parser.add_argument('--train_ids', help='CSV with nct_id; train only on these trials')
    parser.add_argument('--sanitize_all_text', action='store_true',
                        help='also drop post-hoc sentences from the criteria and titles (a sensitivity check)')
    parser.add_argument('--no_outcome_fields', action='store_true',
                        help='leave out the outcome text, counts and time frame (a sensitivity check)')
    parser.add_argument('--hint_inputs_only', action='store_true',
                        help='use only the phase, criteria, drugs and diseases, which HINT also reads')
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--n_jobs', type=int, default=1, help='text fields fit in parallel')
    args = parser.parse_args()

    studies = RF.load_studies(args.data_path)
    top = load_top(args.hint_path)
    top_ids = set(top.nct_id) | top_test_ids(args.hint_path)
    votes = cto_votes(args.cto_path, studies, args.cto_pattern)
    score = pd.concat([pd.read_csv(p, usecols=['nct_id', 'phase']) for p in args.score], ignore_index=True)
    if args.fetch_records:
        pool = votes.nct_id[~votes.nct_id.isin(top_ids) & (votes.start_date < POOL_BEFORE)]
        n, absent = RF.fetch_records(set(top.nct_id) | set(pool) | set(score.nct_id), args.records[0])
        print(f'requested {n} missing records from ClinicalTrials.gov; {len(absent)} have none'
              + (f' (first: {", ".join(absent[:5])})' if absent else ''), flush=True)
    records = RF.load_records(args.records)
    only = set(pd.read_csv(args.train_ids).nct_id) if args.train_ids else None
    train = training_rows(top, votes, set(records.index), top_ids, args.drop_votes, not args.no_pool, only)
    endpoint = pd.read_csv(args.endpoint_labels)
    sanitized = RF.TEXT if args.sanitize_all_text else RF.SANITIZED
    predict(train, score, endpoint, records, studies, args.n_jobs, args.arms, args.train_on, args.endpoint_column,
            sanitized, not args.no_outcome_fields, args.hint_inputs_only).to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
