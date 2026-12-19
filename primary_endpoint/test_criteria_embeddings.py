"""criteria_embeddings.py with a tiny randomly initialized BERT built offline (no download)."""
import pickle
import textwrap

import pandas as pd
import pytest

import criteria_embeddings as CE
import hint_inputs as HI

VOCAB = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'adults', 'kids', 'with', 'asthma', 'in', 'out', 'no',
         'pregnancy', 'prior', 'therapy']


def top_row(nct_id, criteria):
    return {'nctid': nct_id, 'status': '', 'why_stop': '', 'label': 1, 'phase': 'phase 2', 'diseases': "['asthma']",
            'icdcodes': "['J45']", 'drugs': "['drugx']", 'smiless': "['CCO']", 'criteria': criteria}


def test_criteria_sentences(tmp_path):
    path = tmp_path / 'phase_II_train.csv'
    pd.DataFrame([top_row('NCT1', 'adults'), top_row('NCT2', 'kids')], columns=HI.COLUMNS).to_csv(path, index=False)

    def split_protocol(text):
        return [[f'{text} in'], [f'{text} out']]

    assert CE.criteria_sentences([str(path)], split_protocol) == ['adults in', 'adults out', 'kids in', 'kids out']


@pytest.fixture
def tiny_bert(tmp_path):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    (tmp_path / 'vocab.txt').write_text('\n'.join(VOCAB))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(tmp_path / 'vocab.txt'))
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32)
    return tokenizer, transformers.BertModel(config).eval()


def test_embed_sentences(tiny_bert):
    import numpy as np
    tokenizer, model = tiny_bert
    sentences = ['adults with asthma', 'kids', 'no prior therapy in adults with asthma', 'kids']
    E = CE.embed_sentences(sentences, tokenizer, model, batch_size=2)
    assert E.shape == (4, 16) and E.dtype == np.float32 and np.isfinite(E).all()
    assert np.allclose(E[1], E[3])
    alone = CE.embed_sentences(['kids'], tokenizer, model)
    assert np.allclose(alone[0], E[1], atol=1e-5)  # padding next to a longer sentence does not change the vector
    assert not np.allclose(E[0], E[1])


def test_main_writes_one_vector_per_sentence(tmp_path, tiny_bert, monkeypatch):
    import torch
    import transformers
    tokenizer, model = tiny_bert
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda name: tokenizer)
    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', lambda name: model)
    (tmp_path / 'repo' / 'HINT').mkdir(parents=True)
    (tmp_path / 'repo' / 'HINT' / 'protocol_encode.py').write_text(textwrap.dedent('''
        def split_protocol(text):
            inclusion, _, exclusion = text.partition('|')
            return [inclusion.split(';'), exclusion.split(';')]
    '''))
    pd.DataFrame([top_row('NCT1', 'adults with asthma;kids|pregnancy'), top_row('NCT2', 'kids|prior therapy')],
                 columns=HI.COLUMNS).to_csv(tmp_path / 'phase_I_train.csv', index=False)
    out = tmp_path / 'emb.pkl'
    CE.main(['--hint_repo', str(tmp_path / 'repo'), '--files', str(tmp_path / 'phase_*.csv'), '--save_path', str(out)])
    with open(out, 'rb') as f:
        emb = pickle.load(f)
    assert sorted(emb) == ['adults with asthma', 'kids', 'pregnancy', 'prior therapy']
    assert all(isinstance(v, torch.Tensor) and v.shape == (16,) for v in emb.values())
