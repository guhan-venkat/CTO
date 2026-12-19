import pandas as pd

import endpoint_baselines as EB
import hint_inputs as HI
import registry_model as RM
from test_hint_inputs import record, top_row, write_top


def test_endpoint_baseline_texts(tmp_path):
    path = write_top(tmp_path, {('I', 'train'): [top_row('NCT1', ['asthma'], [['J45']], label=1)],
                                ('II', 'train'): [top_row('NCT1', ['asthma'], [['J45']], label=0),
                                                  top_row('NCT2', ['copd'], [['J44']], label=0)]})
    top = RM.load_top(path)
    endpoint = pd.DataFrame({'nct_id': ['NCT1', 'NCT8', 'NCT9'], 'label': [0, 1, 1]})
    records = {'NCT8': record('NCT8', [('DRUG', 'drugx'), ('DRUG', 'placebo')], ['Asthma']),
               'NCT5': record('NCT5', [('DEVICE', 'stent')], ['gout'])}
    score = pd.DataFrame({'nct_id': ['NCT5'], 'phase': ['III']})
    df = EB.trial_texts(top, endpoint, {'NCT8': 'II', 'NCT9': 'II'}, score, records, HI.disease_to_icd(path))
    assert df.nct_id.tolist() == ['NCT1', 'NCT2', 'NCT8', 'NCT5']  # NCT1 once (first row), NCT9 has no record
    assert df.top_label.tolist()[:2] == [1.0, 0.0] and df.top_label.isna().tolist()[2:] == [True, True]
    assert df.endpoint_label.tolist()[0] == 0 and df.endpoint_label.tolist()[2] == 1
    assert df.endpoint_label.isna().tolist() == [False, True, False, True] and df.scored.tolist() == [False] * 3 + [True]
    assert df.text[0].startswith("phase 1 ['asthma']") and df.text[0].endswith('adults')
    assert df.text[2] == "phase 2 ['asthma'] [\"['J45']\"] ['drugx'] Inclusion Criteria: adults"
    assert df.text[3] == "phase 3 ['gout'] [] [] Inclusion Criteria: adults"


def test_endpoint_baseline_valid_split():
    v = EB.split_valid(200, seed=0)
    assert v.sum() == 20 and (v == EB.split_valid(200, seed=0)).all() and not (v == EB.split_valid(200, seed=1)).all()
