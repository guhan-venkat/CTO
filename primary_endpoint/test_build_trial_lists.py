import json

import pandas as pd

import build_trial_lists as BL
import registry_model as RM


def results(p):
    return {'resultsSection': {'outcomeMeasuresModule': {'outcomeMeasures': [
        {'type': 'PRIMARY', 'analyses': [{'pValue': p, 'nonInferiorityType': 'SUPERIORITY'}]}]}}}


def cache(tmp_path, ps):
    d = tmp_path / 'cache'
    d.mkdir()
    for n, p in ps.items():
        (d / f'{n}.json').write_text(json.dumps(results(p)))
    return str(d)


def votes(rows):
    return pd.DataFrame(rows, columns=['nct_id', 'cto_phase', 'start_date', 'pred_proba']).assign(
        start_date=lambda d: pd.to_datetime(d.start_date))


def studies(posted):
    return pd.DataFrame({'nct_id': list(posted), 'results_first_submitted_date': pd.to_datetime(list(posted.values()))})


def test_train_list(tmp_path):
    top = pd.DataFrame({'nct_id': ['T1', 'T2'], 'phase': ['I', 'II'], 'label': [1, 0]})
    v = votes([('P1', 2, '2010-01-01', 0.9), ('P2', 2, '2015-01-01', 0.9), ('T9', 1, '2010-01-01', 0.1),
               ('P3', 3, '2012-01-01', 0.2)])
    s = studies({'T1': '2012-01-01', 'T2': None, 'P1': '2011-05-02', 'P2': '2016-01-01', 'T9': '2012-01-01',
                 'P3': '2013-01-01'})
    df = BL.train_list(top, {'T9'}, v, s, {'T1', 'T2', 'P1', 'P2', 'T9'}, cache(tmp_path, {'T1': '0.01', 'P1': '0.3'}))
    # T2 has no posted results, P2 started in 2014, T9 is a TOP test trial, P3 has no record
    assert df.nct_id.tolist() == ['P1', 'T1'] and df.label.tolist() == [0, 1]
    assert df.results_first_submitted.astype(str).tolist() == ['2011-05-02', '2012-01-01']


def test_dev_list_and_cto_label(tmp_path):
    v = votes([('D1', 1, '2015-01-01', 0.9), ('D1', 2, '2015-01-01', 0.2), ('D2', 3, '2016-01-01', 0.4),
               ('D3', 2, '2013-01-01', 0.9), ('F1', 2, '2016-01-01', 0.9), ('T1', 2, '2016-01-01', 0.9)])
    s = studies({'D1': '2017-01-01', 'D2': '2018-01-01', 'D3': '2017-01-01', 'F1': '2017-01-01', 'T1': '2017-01-01'})
    c = cache(tmp_path, {'D1': '<0.001', 'D2': '>0.05'})
    df = BL.add_cto_label(BL.dev_list({'T1'}, v, s, {'D1', 'D2', 'D3', 'F1', 'T1'}, {'F1'}, c), v)
    assert df.nct_id.tolist() == ['D1', 'D2']  # D3 started before 2014, F1 held out, T1 in TOP
    assert df.phase.tolist() == ['I', 'III']  # the first CTO file listing the trial
    assert df.label.tolist() == [1, 0] and df.cto_label.tolist() == [1, 0]


def test_human_list(tmp_path):
    gold = pd.DataFrame({'nct_id': ['G1', 'G2', 'G3', 'G4', 'G5'],
                         'phase': ['PHASE2', 'PHASE3', 'PHASE1/PHASE2', 'PHASE2', 'PHASE3'],
                         'start_date': ['2016-01-01', '2017-01-01', '2016-01-01', '2012-01-01', '2016-01-01'],
                         'labels': [1.0, 0.0, 1.0, 1.0, 1.0],
                         'overall_status': ['COMPLETED', 'TERMINATED', 'COMPLETED', 'COMPLETED', 'COMPLETED']})
    s = studies({'G1': '2018-01-01', 'G2': None, 'G5': '2019-01-01'})
    v = votes([('G1', 2, '2016-01-01', 0.8), ('G2', 3, '2017-01-01', 0.1)])
    df = BL.add_cto_label(BL.human_list(gold, {'G5'}, v, s, {'G1', 'G2', 'G3', 'G4', 'G5'},
                                        cache(tmp_path, {'G1': '0.2'})), v)
    # G3 has combined phases, G4 started before 2014, G5 is a TOP trial
    assert df.nct_id.tolist() == ['G1', 'G2']
    assert df.human_label.tolist() == [1, 0] and df.completed.tolist() == [1, 0]
    assert df.label.tolist()[0] == 0 and pd.isna(df.label.tolist()[1])  # G2 has no posted results
    assert df.cto_label.tolist() == [1, 0]
    assert RM.PHASE_NAME == {1: 'I', 2: 'II', 3: 'III'}
