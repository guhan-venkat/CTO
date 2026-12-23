import pandas as pd
import pytest

import train_spot as TS


def hint_file(path, ids):
    pd.DataFrame({c: [None if c == 'criteria' else c] * len(ids) for c in TS.COLUMNS}
                 | {'nctid': ids, 'label': 1, 'extra': 0}).to_csv(path, index=False)


def test_read_trials_joins_the_registry_fields(tmp_path):
    hint_file(tmp_path / 'phase_I_train.csv', ['A', 'B'])
    hint_file(tmp_path / 'phase_II_train.csv', ['B', 'C', 'D'])
    fields = pd.DataFrame({'nct_id': ['A', 'B', 'C', 'D'], 'title': ['a', 'b', 'c', None], 'date': ['2010-01-01'] * 4})
    d = TS.read_trials([str(tmp_path / 'phase_*_train.csv')], fields).sort_values('nctid')
    assert d.nctid.tolist() == ['A', 'B', 'C']  # one row per trial, and none without a title
    assert d.title.tolist() == ['a', 'b', 'c'] and d.criteria.tolist() == ['', '', '']
    with pytest.raises(FileNotFoundError):
        TS.read_trials([str(tmp_path / 'none_*.csv')], fields)


def test_hold_out_splits_once_and_the_same_way():
    d = pd.DataFrame({'nctid': range(50)})
    train, held = TS.hold_out(d)
    assert len(held) == 5 and sorted([*train.nctid, *held.nctid]) == list(range(50))
    assert TS.hold_out(d)[1].nctid.tolist() == held.nctid.tolist()


def test_stand_in_gives_classes_but_no_module_attributes():
    module = TS.stand_in('rdt.transformers')
    assert isinstance(module.LabelEncoder, type) and not hasattr(module, '__file__')
