import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import evaluate_endpoint as EV


def test_paired_delta_of_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    assert EV.paired_delta(y, p, p, resamples=200) == (0.0, 0.0, 0.0)


def test_paired_delta_brackets_a_real_gain():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    weak, strong = y + rng.normal(0, 2, 400), y + rng.normal(0, 0.5, 400)
    delta, low, high = EV.paired_delta(y, weak, strong, resamples=300)
    assert 0 < low < delta < high


def test_average_seeds(tmp_path):
    for seed, probs in enumerate([[0.2, 0.6], [0.4, 0.8]]):
        pd.DataFrame({'nct_id': ['NCT1', 'NCT2'], 'phase': ['II', 'III'], 'file': 'x', 'prob': probs}).to_csv(
            tmp_path / f'hint_s{seed}.csv', index=False)
    avg = EV.average_seeds(str(tmp_path / 'hint_s*.csv'), 'hint')
    assert avg.hint.tolist() == pytest.approx([0.3, 0.7])
    with pytest.raises(FileNotFoundError):
        EV.average_seeds(str(tmp_path / 'none_*.csv'), 'x')


def test_auc_matches_scikit_learn_with_ties():
    rng = np.random.default_rng(4)
    y, p = rng.integers(0, 2, 300), rng.integers(0, 20, 300) / 20
    assert EV.auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_within_phase_auc_ignores_ranking_between_phases():
    # b only shifts each phase by its success rate: better over all pairs, the same within every phase
    rng = np.random.default_rng(5)
    phase = np.repeat(['II', 'III'], 300)
    y = (rng.random(600) < np.where(phase == 'II', 0.3, 0.8)).astype(int)
    a = rng.normal(size=600) + 0.5 * y
    df = pd.DataFrame({'nct_id': [f'NCT{i:08d}' for i in range(600)], 'phase': phase, 'label': y, 'a': a,
                       'b': a + 5 * (phase == 'III')})
    rows = {r['phase']: r for r in EV.compare(df, 'a', 'b', resamples=100)}
    assert rows['all']['ci_low'] > 0
    assert rows['within']['delta'] == rows['within']['ci_low'] == rows['within']['ci_high'] == 0
    pairs = {p: y[phase == p].sum() * (1 - y[phase == p]).sum() for p in ['II', 'III']}
    expected = sum(rows[p]['auc_model'] * pairs[p] for p in pairs) / sum(pairs.values())
    assert rows['within']['auc_model'] == pytest.approx(expected)


def frame(n=120, seed=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({'nct_id': [f'NCT{i:08d}' for i in range(n)], 'phase': ['II', 'III', 'I'] * (n // 3),
                         'label': y, 'a': y + rng.normal(0, 1, n), 'b': y + rng.normal(0, 0.5, n)})


def test_compare_skips_small_groups_and_missing_predictions():
    df = frame()
    df.loc[:9, 'b'] = np.nan
    rows = EV.compare(df, 'a', 'b', resamples=100)
    assert [r['phase'] for r in rows] == ['all', 'within', 'I', 'II', 'III']
    assert rows[0]['n'] == 110
    rows = EV.compare(df[df.phase != 'I'].iloc[:50], 'a', 'b', resamples=100)
    assert [r['phase'] for r in rows] == ['all', 'within']


def test_compare_does_not_depend_on_row_order():
    df = frame()
    a = EV.compare(df, 'a', 'b', resamples=200)
    b = EV.compare(df.sample(frac=1, random_state=0), 'a', 'b', resamples=200)
    assert a == b


def test_main_scores_another_label_column(tmp_path):
    df = frame()
    labels = df[['nct_id', 'label']].assign(second=1 - df.label)
    labels.loc[:9, 'second'] = np.nan  # trials without the second label are skipped
    labels.to_csv(tmp_path / 'labels.csv', index=False)
    df[['nct_id', 'phase', 'a', 'b']].to_csv(tmp_path / 'preds.csv', index=False)
    args = ['--labels', str(tmp_path / 'labels.csv'), '--predictions', str(tmp_path / 'preds.csv'),
            '--compare', 'a:b', '--resamples', '50']
    EV.main(args + ['--save_path', str(tmp_path / 'one.csv')])
    EV.main(args + ['--label_column', 'second', '--save_path', str(tmp_path / 'two.csv')])
    one, two = pd.read_csv(tmp_path / 'one.csv'), pd.read_csv(tmp_path / 'two.csv')
    assert one.n.iloc[0] == 120 and two.n.iloc[0] == 110
    assert one.auc_model.iloc[0] > 0.5 > two.auc_model.iloc[0]


def test_main_needs_predictions_and_a_known_column(tmp_path):
    frame()[['nct_id', 'label']].to_csv(tmp_path / 'labels.csv', index=False)
    with pytest.raises(SystemExit):
        EV.main(['--labels', str(tmp_path / 'labels.csv'), '--compare', 'a:b'])
    frame()[['nct_id', 'phase', 'a', 'b']].to_csv(tmp_path / 'preds.csv', index=False)
    with pytest.raises(SystemExit):
        EV.main(['--labels', str(tmp_path / 'labels.csv'), '--predictions', str(tmp_path / 'preds.csv'),
                 '--compare', 'a:b', '--label_column', 'missing'])
