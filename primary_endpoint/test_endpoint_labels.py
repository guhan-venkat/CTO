import json

import pandas as pd
import pytest

import endpoint_labels as EL


def analysis(p, kind='SUPERIORITY'):
    return {'pValue': p, 'nonInferiorityType': kind}


def outcome(kind, *ps):
    return {'type': kind, 'analyses': [a if isinstance(a, dict) else analysis(a) for a in ps]}


def study(*outcomes):
    return {'resultsSection': {'outcomeMeasuresModule': {'outcomeMeasures': list(outcomes)}}}


@pytest.mark.parametrize('value, expected', [
    ('0.03', 0.03), ('.2', 0.2), ('p = 0.2', 0.2), ('=0.3181', 0.3181), ('1.2e-5', 1.2e-5), ('0.05', 0.05),
    (0.4, 0.4), ('=1', 1.0),
    ('0,03', 0.03), ('0,30', 0.30),  # decimal comma
    ('0. 9818', 0.9818),  # space after the decimal point
    ('>0.01', None), ('>.04', None),  # a lower bound under 0.05 cannot decide the label
    ('> 0.999', 0.999), ('>=0.99', 0.99), ('≥0.5', 0.5), ('>0.05', 0.05),  # ...one at or above 0.05 says 'not met'
    ('-1.75', None), ('<-0.001', None), ('1.2', None), ('<0455', None),  # not a p-value
    (None, None), ('NA', None), ('NS', None), ('', None),
])
def test_parse_p_value(value, expected):
    assert EL.parse_p_value(value) == expected


@pytest.mark.parametrize('value, bound', [('<0.05', 0.05), ('< 0.001', 0.001), ('<.0001', 0.0001), ('<=0.05', 0.05),
                                          ('≤0.05', 0.05), ('＜0.05', 0.05)])
def test_less_than_reads_just_under_the_bound(value, bound):
    p = EL.parse_p_value(value)
    assert p < bound and p == pytest.approx(bound)


def test_less_and_less_or_equal_agree():
    assert EL.parse_p_value('≤0.05') == EL.parse_p_value('<=0.05') == EL.parse_p_value('<0.05')
    assert EL.endpoint_label(EL.parse_p_value('≤0.05')) == 1


def test_less_than_zero_is_floored_at_zero():
    assert EL.parse_p_value('<0') == 0.0 and EL.parse_p_value('<0.000') == 0.0


def test_first_primary_outcome_with_a_p_value_decides():
    s = study(outcome('SECONDARY', '0.001'), outcome('PRIMARY'), outcome('PRIMARY', 'NA'),
              outcome('PRIMARY', '0.30', '0.04'), outcome('PRIMARY', '0.001'))
    assert EL.primary_endpoint_p(s) == 0.04
    assert EL.primary_endpoint_p(s, first=True) == 0.30
    assert EL.n_analyses(s) == 2


def test_lower_bounds():
    # '>0.05' on the first primary outcome means it was not met: the label stays 0 rather than moving on to a later
    # outcome; '>0.01' says nothing about significance and is skipped
    assert EL.label_fields(study(outcome('PRIMARY', '>0.05'), outcome('PRIMARY', '0.01')))['label'] == 0
    s = study(outcome('PRIMARY', '>0.01', '0.20'))
    assert EL.primary_endpoint_p(s) == 0.20 and EL.n_analyses(s) == 1
    assert EL.primary_endpoint_p(study(outcome('PRIMARY', '>0.01'), outcome('PRIMARY', '0.03'))) == 0.03


def test_superiority_variant_ignores_non_inferiority_tests():
    s = study(outcome('PRIMARY', analysis('0.01', 'NON_INFERIORITY'), analysis('0.30'),
                      analysis('0.20', 'SUPERIORITY_OR_OTHER')))
    fields = EL.label_fields(s)
    assert fields['label'] == 1 and fields['p_value'] == 0.01 and fields['n_analyses'] == 3
    assert fields['label_superiority'] == 0 and fields['p_value_superiority'] == 0.20
    assert fields['label_first'] == 1 and fields['p_value_first'] == 0.01


def test_superiority_variant_moves_to_the_next_primary_outcome():
    s = study(outcome('PRIMARY', analysis('0.01', 'EQUIVALENCE')), outcome('PRIMARY', analysis('0.40')))
    assert EL.primary_endpoint_p(s) == 0.01
    assert EL.primary_endpoint_p(s, superiority_only=True) == 0.40
    only_ni = study(outcome('PRIMARY', analysis('0.01', 'NON_INFERIORITY_OR_EQUIVALENCE')))
    assert EL.label_fields(only_ni)['label_superiority'] is None


def test_secondary_outcomes_never_label():
    assert EL.primary_endpoint_p(study(outcome('SECONDARY', '0.01'))) is None
    assert EL.primary_endpoint_p({}) is None
    assert EL.primary_endpoint_p(None) is None
    assert EL.n_analyses(None) == 0


def test_threshold():
    assert EL.endpoint_label(0.0499) == 1
    assert EL.endpoint_label(0.05) == 0
    assert EL.endpoint_label(None) is None


def test_fresh_query_dates():
    q = EL.fresh_query('2024-10-02')
    assert 'AREA[ResultsFirstPostDate]RANGE[2024-10-03,MAX]' in q
    assert 'AREA[InterventionType](DRUG OR BIOLOGICAL)' in q
    assert 'RANGE[2024-10-03,2026-10-30]' in EL.fresh_query('2024-10-02', '2026-10-30')


def fresh_study(nct_id, phases, start, p):
    s = study(outcome('PRIMARY', p)) if p else {}
    s['protocolSection'] = {'identificationModule': {'nctId': nct_id}, 'designModule': {'phases': phases},
                            'statusModule': {'startDateStruct': {'date': start}}}
    return s


def test_fresh_set_filters_and_drops_results():
    studies = [
        fresh_study('NCT1', ['PHASE2'], '2016-03', '0.01'),
        fresh_study('NCT2', ['PHASE3'], '2018-01-05', '0.2'),
        fresh_study('NCT3', ['PHASE2', 'PHASE3'], '2018-01-05', '0.01'),  # combined phases
        fresh_study('NCT4', ['PHASE2'], '2012-01-01', '0.01'),  # started before the cutoff
        fresh_study('NCT5', ['PHASE2'], '2018-01-01', None),  # no primary p-value
        fresh_study('NCT6', ['PHASE1'], '2018-01-01', '0.01'),  # excluded
        fresh_study('NCT7', ['PHASE4'], '2018-01-01', '0.01'),
    ]
    df, records = EL.fresh_set(studies, exclude={'NCT6'})
    assert df.nct_id.tolist() == ['NCT1', 'NCT2']
    assert df.phase.tolist() == ['II', 'III']
    assert df.label.tolist() == [1, 0] and df.n_analyses.tolist() == [1, 1]
    assert all('resultsSection' not in r for r in records)
    assert [r['protocolSection']['identificationModule']['nctId'] for r in records] == ['NCT1', 'NCT2']


def write_cache(tmp_path, studies):
    for nct_id, s in studies.items():
        (tmp_path / f'{nct_id}.json').write_text(json.dumps(s))


def test_label_trials_reads_the_cache(tmp_path):
    write_cache(tmp_path, {'NCT1': study(outcome('PRIMARY', '0.01')), 'NCT2': study(outcome('PRIMARY', '0.5')),
                           'NCT3': study(outcome('SECONDARY', '0.01'))})
    df, failed = EL.label_trials(['NCT1', 'NCT2', 'NCT3'], str(tmp_path))
    assert failed == []
    assert df.columns.tolist() == ['nct_id'] + EL.LABEL_COLUMNS
    assert df[['nct_id', 'p_value', 'label']].to_dict('list') == {'nct_id': ['NCT1', 'NCT2'], 'p_value': [0.01, 0.5],
                                                                  'label': [1, 0]}


def test_fetch_failures_are_reported_not_read_as_unlabeled(tmp_path, monkeypatch):
    write_cache(tmp_path, {'NCT1': study(outcome('PRIMARY', '0.01'))})

    def fake_get(params, url=EL.API, tries=5, timeout=120):
        if url.endswith('NCT2'):
            return None  # 404: no such trial
        raise EL.FetchError('timed out')

    monkeypatch.setattr(EL, '_get', fake_get)
    df, failed = EL.label_trials(['NCT1', 'NCT2', 'NCT3'], str(tmp_path))
    assert df.nct_id.tolist() == ['NCT1'] and failed == ['NCT3']
    assert not (tmp_path / 'NCT3.json').exists()

    trials = tmp_path / 'trials.csv'
    pd.DataFrame({'nct_id': ['NCT1', 'NCT3']}).to_csv(trials, index=False)
    out = tmp_path / 'labels.csv'
    with pytest.raises(SystemExit):
        EL.main(['--trials', str(trials), '--cache_dir', str(tmp_path), '--save_path', str(out)])
    assert not out.exists()
    EL.main(['--trials', str(trials), '--cache_dir', str(tmp_path), '--save_path', str(out), '--allow_fetch_failures'])
    assert pd.read_csv(out).nct_id.tolist() == ['NCT1']


def test_get_raises_after_repeated_failures(monkeypatch):
    class Response:
        status_code = 503

    class FakeRequests:
        RequestException = OSError

        @staticmethod
        def get(url, params=None, timeout=None):
            return Response()

    monkeypatch.setitem(__import__('sys').modules, 'requests', FakeRequests)
    monkeypatch.setattr(EL.time, 'sleep', lambda s: None)
    with pytest.raises(EL.FetchError):
        EL._get({}, tries=2)
