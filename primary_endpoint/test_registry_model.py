import json

import numpy as np
import pandas as pd
import pytest

import registry_features as RF
import registry_model as RM

PHASES = ['I', 'II', 'III']


def ctgov_record(nct_id, good):
    word = 'superior response' if good else 'toxicity concern'
    return {'protocolSection': {
        'identificationModule': {'nctId': nct_id, 'officialTitle': f'Study of drugx with {word}', 'briefTitle': 'x'},
        'designModule': {'designInfo': {'allocation': 'RANDOMIZED' if good else 'NA'}},
        'outcomesModule': {'primaryOutcomes': [{'measure': f'{word} rate', 'timeFrame': '12 weeks'}],
                           'secondaryOutcomes': [{'measure': f'{word} score'}]},
        'eligibilityModule': {'eligibilityCriteria': f'adults with {word} history', 'minimumAge': '18 Years',
                              'maximumAge': '75 Years' if good else '65 Years'},
        'descriptionModule': {'briefSummary': f'This trial measures {word} in adults.'},
        'conditionsModule': {'conditions': ['Asthma'], 'keywords': [word]},
        'armsInterventionsModule': {'armGroups': [{'type': 'EXPERIMENTAL', 'description': f'drugx for {word}'}],
                                    'interventions': [{'type': 'DRUG', 'name': f'drugx {word}'}]},
    }}


def top_frame(n, start=0, phase='II'):
    labels = [(i // 2) % 2 for i in range(n)]
    return pd.DataFrame({
        'nctid': [f'NCT{start + i:08d}' for i in range(n)], 'status': 'completed', 'why_stop': '',
        'label': labels, 'phase': phase, 'diseases': "['asthma']", 'icdcodes': '["[\'J45\']"]',
        'drugs': "['drugx', 'drugy']", 'smiless': "['C']",
        'criteria': ['adults with superior response history' if y else 'adults with toxicity concern history'
                     for y in labels]})


@pytest.fixture
def hint_path(tmp_path):
    for k, phase in enumerate(PHASES):
        top_frame(40, 1000 * k, phase).to_csv(tmp_path / f'phase_{phase}_train.csv', index=False)
        top_frame(10, 1000 * k + 500, phase).to_csv(tmp_path / f'phase_{phase}_valid.csv', index=False)
        top_frame(10, 1000 * k + 800, phase).to_csv(tmp_path / f'phase_{phase}_test.csv', index=False)
    return str(tmp_path)


def test_load_top(hint_path):
    top = RM.load_top(hint_path)
    assert len(top) == 150 and top.phase.iloc[0] == 'I' and set(top.split) == {'train', 'valid'}
    assert top.hint_drugdis.iloc[0] == 'drugx ; drugy || asthma || J45'
    assert RM.top_test_ids(hint_path) == {f'NCT{1000 * k + 800 + i:08d}' for k in range(3) for i in range(10)}


def test_expand_splits_a_soft_label_into_weighted_rows():
    idx, y, w = RM._expand([1], np.array([0.0, 0.7]), np.array([1.0, 0.25]))
    assert idx.tolist() == [1, 1] and y.tolist() == [1, 0]
    assert w == pytest.approx([0.175, 0.075])


def test_vote_inputs_leave_out_votes_about_other_trials():
    votes = pd.DataFrame({'nct_id': ['NCT1'], 'cto_phase': [2], 'status': [1], 'linkage': [1], 'stock_price': [1],
                          'new_headlines': [1], 'update_more_recent': [1], 'hint_train': [1], 'pred_proba': [0.9],
                          'gpt': [1], 'results_reported': [0]})
    X = RM.vote_inputs(votes)
    assert not {'linkage', 'stock_price', 'new_headlines', 'update_more_recent', 'hint_train', 'pred_proba',
                'gpt'} & set(X.columns)
    assert X.status.iloc[0] == 1 and np.isnan(X.amendments.iloc[0]) and X.cto_phase.iloc[0] == 2


def write_cto(tmp_path, rows):
    for i in [1, 2, 3]:
        pd.DataFrame([r for r in rows if r['phase'] == i]).drop(columns='phase').to_csv(
            tmp_path / f'phase{i}_CTO_rf.csv', index=False)


def test_pool_and_soft_labels(tmp_path, hint_path):
    top = RM.load_top(hint_path)
    top_ids = set(top.nct_id) | RM.top_test_ids(hint_path)
    rows = [{'nct_id': n, 'phase': {'I': 1, 'II': 2, 'III': 3}[p], 'status': y, 'pvalues': y, 'linkage': 1 - y}
            for n, p, y in zip(top.nct_id, top.phase, top.label)]
    pool_ids = ['NCT90000001', 'NCT90000002', 'NCT90000003', 'NCT90000004']
    rows += [{'nct_id': n, 'phase': 2, 'status': 1, 'pvalues': 1, 'linkage': 0} for n in pool_ids]
    rows += [{'nct_id': 'NCT00000800', 'phase': 1, 'status': 1, 'pvalues': 1, 'linkage': 0}]  # a TOP test trial
    write_cto(tmp_path, rows)
    ids = [r['nct_id'] for r in rows]
    studies = pd.DataFrame({'nct_id': ids, 'overall_status': 'COMPLETED', 'why_stopped': None,
                            'results_first_submitted_date': pd.NaT, 'start_date': pd.Timestamp('2010-01-01')})
    studies.loc[studies.nct_id == 'NCT90000002', 'start_date'] = pd.Timestamp('2015-01-01')
    votes = RM.cto_votes(str(tmp_path), studies)
    record_ids = set(ids) - {'NCT90000003'}
    train = RM.training_rows(top, votes, record_ids, top_ids)

    pool = train[train.source == 'pool']
    assert pool.nct_id.tolist() == ['NCT90000001', 'NCT90000004']
    assert (pool.weight == RM.POOL_WEIGHT).all() and (pool.phase == 'II').all()
    assert ((pool.y > 0) & (pool.y < 1)).all()
    assert (train[train.source == 'top'].weight == 1).all() and len(train) == len(top) + 2

    no_pool = RM.training_rows(top, votes, record_ids, top_ids, with_pool=False)
    assert no_pool.nct_id.tolist() == top.nct_id.tolist()
    few = {'NCT90000004', top.nct_id.iloc[0]}
    kept = RM.training_rows(top, votes, record_ids, top_ids, only=few)
    assert set(kept.nct_id) == few and kept.index.tolist() == list(range(len(kept)))


def test_a_dropped_vote_does_not_reach_the_soft_label():
    n = 200
    y = np.arange(n) % 2
    top = pd.DataFrame({'nct_id': [f'NCT{i:08d}' for i in range(n)], 'phase': 'II', 'label': y})
    votes = pd.DataFrame({'nct_id': top.nct_id, 'cto_phase': 2, 'pvalues': y, 'sites': 1})
    pool = pd.DataFrame({'nct_id': ['NCT90000001', 'NCT90000002'], 'cto_phase': 2, 'pvalues': [0, 1], 'sites': 1})
    low, high = RM.soft_labels(top, votes, pool)
    assert low < 0.2 and high > 0.8
    low, high = RM.soft_labels(top, votes, pool, drop_votes=['pvalues'])
    assert low == high
    with pytest.raises(ValueError, match='no such vote'):
        RM.soft_labels(top, votes, pool, drop_votes=['p_values'])


@pytest.fixture
def model_inputs(hint_path, tmp_path_factory):
    top = RM.load_top(hint_path)
    score = pd.DataFrame({'nct_id': [f'NCT5{i:07d}' for i in range(12)], 'phase': ['II', 'III'] * 6})
    good = dict(zip(top.nct_id, top.label)) | {n: i % 2 for i, n in enumerate(score.nct_id)}
    path = tmp_path_factory.mktemp('records') / 'records.jsonl'
    path.write_text(''.join(json.dumps(ctgov_record(n, g)) + '\n' for n, g in good.items()))
    records = RF.load_records([str(path)])
    studies = pd.DataFrame({'nct_id': list(good), 'start_date': pd.Timestamp('2010-01-01'),
                            'study_first_submitted_date': pd.Timestamp('2009-12-01'), 'number_of_arms': '2',
                            'has_dmc': 't', 'is_fda_regulated_drug': 'f', 'source_class': 'INDUSTRY'})
    train = pd.DataFrame({'nct_id': top.nct_id, 'phase': top.phase, 'y': top.label.astype(float), 'weight': 1.0,
                          'source': 'top', 'hint_criteria': top.hint_criteria, 'hint_drugdis': top.hint_drugdis})
    endpoint = pd.DataFrame({'nct_id': top.nct_id[::2], 'label': top.label[::2]})
    return train, score, endpoint, records, studies


def test_predict(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    out = RM.predict(train, score, endpoint, records, studies)
    assert out.columns.tolist() == ['nct_id', 'phase', 'top_label', 'endpoint_label']
    assert out.nct_id.tolist() == score.nct_id.tolist()
    assert out[['top_label', 'endpoint_label']].apply(lambda c: c.between(0, 1).all()).all()
    good = out.iloc[1::2]
    bad = out.iloc[::2]
    assert good.top_label.mean() > bad.top_label.mean()


def test_endpoint_model_never_sees_the_top_label(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    a = RM.predict(train, score, endpoint, records, studies)
    b = RM.predict(train.assign(y=1 - train.y), score, endpoint, records, studies)
    assert np.array_equal(a.endpoint_label.values, b.endpoint_label.values)
    assert not np.allclose(a.top_label.values, b.top_label.values)


def test_text_scores_in_parallel_match(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    channels = RF.text_channels(train, records)
    y, w = train.y.values, train.weight.values
    is_train = np.arange(len(train)) < 120
    is_score = ~is_train
    a = RM.text_scores(channels, y, w, is_train, is_score, train.nct_id.values, n_jobs=1)
    b = RM.text_scores(channels, y, w, is_train, is_score, train.nct_id.values, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    assert a.notna().all().all() and list(a.columns) == [f'txt_{k}' for k in channels]


def test_folds_never_split_a_trial():
    # 30 trials, some with two or three rows (a trial in two TOP phase files, a pool trial in several CTO phases)
    groups = np.array([f'NCT{i}' for i in range(30)] + ['NCT1', 'NCT2', 'NCT3', 'NCT3', 'NCT7'] * 2)
    train_idx = np.arange(len(groups))[::-1]
    folds = RM.oof_folds(train_idx, groups, folds=5, seed=0)
    assert len(folds) == 5
    held = np.concatenate([b for _, b in folds])
    assert sorted(held) == sorted(train_idx)  # every row is held out exactly once
    for fit_rows, held_rows in folds:
        assert not set(groups[fit_rows]) & set(groups[held_rows])
        assert set(fit_rows) | set(held_rows) == set(train_idx)


def test_text_scores_of_a_duplicated_trial_are_not_fit_on_itself():
    # Each trial six times with its own random label, and a text that only identifies the trial. With row folds a
    # held-out row's copies sit in the fit rows and its score memorizes the label (AUC about 1.0); with trial folds
    # all copies are held out together and there is nothing to learn.
    from sklearn.metrics import roc_auc_score
    ids = pd.Series([f'NCT{i:08d}' for i in range(150)])
    rows = pd.concat([ids] * 6, ignore_index=True)
    y = np.tile(np.random.default_rng(0).integers(0, 2, 150).astype(float), 6)
    T = RM.text_scores({'id': rows}, y, np.ones(len(rows)), np.ones(len(rows), bool), np.zeros(len(rows), bool),
                       rows.values)
    assert roc_auc_score(y, T.txt_id) < 0.7


def test_predict_refuses_scored_trials_it_cannot_use(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    with pytest.raises(ValueError, match='no registry record'):
        RM.predict(train, pd.concat([score, pd.DataFrame({'nct_id': ['NCT99999999'], 'phase': ['II']})]), endpoint,
                   records, studies)
    with pytest.raises(ValueError, match='also training trials'):
        RM.predict(train, pd.concat([score, train[['nct_id', 'phase']].head(1)]), endpoint, records, studies)


def test_cto_label():
    votes = pd.DataFrame({'nct_id': ['NCT1', 'NCT1', 'NCT2'], 'cto_phase': [1, 2, 2], 'pred_proba': [0.9, 0.2, 0.5]})
    y = RM.cto_label(votes, ['NCT1', 'NCT1', 'NCT2', 'NCT3'], pd.Series(['I', 'II', 'II', 'II']))
    assert y[:3].tolist() == [1.0, 0.0, 0.0] and np.isnan(y[3])
    strict, p = (RM.cto_label(votes, ['NCT1', 'NCT2'], pd.Series(['I', 'II']), cut) for cut in (0.95, None))
    assert strict.tolist() == [0.0, 0.0] and p.tolist() == [0.9, 0.5]


def test_cto_label_arm(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    train = train.assign(y_cto=train.y.values)
    train.loc[train.index[:20], 'y_cto'] = np.nan
    out = RM.predict(train, score, endpoint, records, studies, arms=['top_label', 'cto_label'])
    assert out.columns.tolist() == ['nct_id', 'phase', 'top_label', 'cto_label']
    assert out.cto_label.between(0, 1).all()


def test_hint_inputs_only_ignores_the_other_fields(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    changed = records.assign(allocation='NA', primary_text='another outcome', official_title='another title')
    a, b = (RM.predict(train, score, endpoint, r, studies, arms=['top_label'], hint_inputs=True)
            for r in (records, changed))
    pd.testing.assert_frame_equal(a, b)


def test_same_trial_training_rows():
    rows = pd.DataFrame({'nct_id': ['A', 'A', 'B', 'C', 'D', 'E', 'S'],
                         'source': ['top', 'top', 'top', 'pool', 'pool', 'top', 'score'],
                         'y': [1, 1, 0, 0.7, 0.2, 1, np.nan], 'y_cto': [1, 1, 0, 1, np.nan, 0, np.nan],
                         'weight': [1, 1, 1, 0.25, 0.25, 1, 1]})
    y_end = np.array([0, 0, 1, 1, 0, np.nan, np.nan])
    default = RM.arm_masks(rows, y_end, ['top_label', 'endpoint_label', 'cto_label'])
    assert default['top_label'][2].tolist() == [True] * 6 + [False]
    assert default['endpoint_label'][2].tolist() == [True, False, True, True, True, False, False]
    assert default['cto_label'][2].tolist() == [True, True, True, True, False, True, False]
    assert default['top_label'][1].tolist() == [1, 1, 1, 0.25, 0.25, 1, 1]

    same = RM.arm_masks(rows, y_end, RM.ARMS, 'endpoint_trials')
    assert same['top_label'][2].tolist() == same['endpoint_label'][2].tolist() == [True, False, True, True, True,
                                                                                    False, False]
    assert (same['top_label'][1] == 1).all()
    assert same['cto_label'][2].tolist() == [True, False, True, True, False, False, False]
    # one group's label switched at a time: rows 0 to 2 are TOP's, rows 3 and 4 the pool's
    used, y_top = same['top_label'][2], rows.y.values
    assert same['endpoint_on_top'][0][used].tolist() == [y_end[0], y_end[2], y_top[3], y_top[4]]
    assert same['endpoint_on_pool'][0][used].tolist() == [y_top[0], y_top[2], y_end[3], y_end[4]]
    with pytest.raises(ValueError, match='endpoint_trials'):
        RM.arm_masks(rows, y_end, ['endpoint_on_top'])
    top_only = RM.arm_masks(rows, y_end, ['top_label', 'endpoint_label'], 'top_with_endpoint')
    assert top_only['top_label'][2].tolist() == top_only['endpoint_label'][2].tolist() == [True, False, True, False,
                                                                                            False, False, False]


def test_matched_arms_train_on_the_same_trials(model_inputs):
    train, score, endpoint, records, studies = model_inputs
    out = RM.predict(train, score, endpoint, records, studies, train_on='top_with_endpoint')
    assert out[['top_label', 'endpoint_label']].apply(lambda c: c.between(0, 1).all()).all()
