"""Smoke test of train_hint.py against a stub of HINT's package: the same module and class names and call signatures as
the TOP repository's HINT/, with a two-weight model in place of the real encoders."""
import csv
import pickle
import sys
import textwrap

import pytest

torch = pytest.importorskip('torch')

import train_hint as TH  # noqa: E402

STUB = {
    '__init__.py': '',
    'protocol_encode.py': '''
        import torch

        def load_sentence_2_vec():
            return {}

        class Protocol_Embedding(torch.nn.Module):
            def __init__(self, output_dim, highway_num, device):
                super().__init__()
    ''',
    'molecule_encode.py': '''
        import torch

        def smiles2mpnnfeature(smiles):
            return len(smiles)

        class MPNN(torch.nn.Module):
            def __init__(self, mpnn_hidden_size, mpnn_depth, device):
                super().__init__()
    ''',
    'icdcode_encode.py': '''
        import torch

        def build_icdcode2ancestor_dict():
            return {}

        class GRAM(torch.nn.Module):
            def __init__(self, embedding_dim, icdcode2ancestor, device):
                super().__init__()
    ''',
    'dataloader.py': '''
        import csv
        import random

        import torch

        from HINT.protocol_encode import load_sentence_2_vec

        sentence2vec = load_sentence_2_vec()

        class Loader:
            """Reshuffles with Python's random on every pass, so an unseeded generator would change the result."""

            def __init__(self, rows, shuffle, batch_size):
                self.rows, self.shuffle, self.batch_size = rows, shuffle, batch_size

            def __iter__(self):
                rows = list(self.rows)
                if self.shuffle:
                    random.shuffle(rows)
                for b in range(0, len(rows), self.batch_size):
                    chunk = rows[b:b + self.batch_size]
                    yield ([r['nctid'] for r in chunk], torch.tensor([float(r['label']) for r in chunk]),
                           [r['smiless'] for r in chunk], [r['icdcodes'] for r in chunk],
                           [r['criteria'] for r in chunk])

        def csv_three_feature_2_dataloader(csvfile, shuffle, batch_size):
            with open(csvfile) as f:
                return Loader(list(csv.DictReader(f)), shuffle, batch_size)
    ''',
    'model.py': '''
        import torch

        class ADMET(torch.nn.Module):
            def set_device(self, device):
                self.device = device

        class HINTModel(torch.nn.Module):
            def __init__(self, molecule_encoder, disease_encoder, protocol_encoder, device, global_embed_size,
                         highway_num_layer, prefix_name, gnn_hidden_size, epoch, lr, weight_decay):
                super().__init__()
                self.epoch = epoch
                self.linear = torch.nn.Linear(2, 1)

            def init_pretrain(self, admet):
                self.admet = admet

            def forward(self, smiles, icdcodes, criteria):
                x = torch.tensor([[len(s) / 10, len(c) / 10] for s, c in zip(smiles, criteria)])
                return self.linear(x)

            def loss(self, logits, labels):
                return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    ''',
}
COLUMNS = ['nctid', 'status', 'why_stop', 'label', 'phase', 'diseases', 'icdcodes', 'drugs', 'smiless', 'criteria']


def write_csv(path, n, start=0):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow([f'NCT{start + i:08d}', '', '', i % 2, '', "['asthma']", "['J45']", "['drugx']",
                        'C' * (1 + i % 5), 'adults ' * (1 + i % 3)])


@pytest.fixture
def top_repo(tmp_path, monkeypatch):
    for name, code in STUB.items():
        (tmp_path / 'HINT').mkdir(exist_ok=True)
        (tmp_path / 'HINT' / name).write_text(textwrap.dedent(code))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from HINT.model import ADMET
    (tmp_path / 'save_model').mkdir()
    torch.save(ADMET(), tmp_path / 'save_model' / 'admet_model.ckpt')
    for phase, n in [('I', 40), ('II', 24), ('III', 1)]:  # Phase III has too few rows and is skipped
        write_csv(tmp_path / f'train_{phase}.csv', n)
        write_csv(tmp_path / f'score_{phase}.csv', 6, start=500)
    with open(tmp_path / 'emb.pkl', 'wb') as f:
        pickle.dump({'adults': torch.zeros(3), 'kids': torch.ones(3)}, f)
    yield tmp_path
    for name in [m for m in sys.modules if m == 'HINT' or m.startswith('HINT.')]:
        del sys.modules[name]


def run(seed, out):
    TH.main(['--train', 'train_{phase}.csv', '--score', 'score_{phase}.csv', '--embeddings', 'emb.pkl',
             '--seed', str(seed), '--save_path', str(out)])
    with open(out) as f:
        return list(csv.DictReader(f))


def test_train_hint_runs_and_is_seeded(top_repo, capsys):
    a = run(0, top_repo / 'a.csv')
    assert '2 criteria sentences have an embedding' in capsys.readouterr().out
    assert [r['phase'] for r in a] == ['I'] * 6 + ['II'] * 6
    assert all(0 < float(r['prob']) < 1 for r in a)
    assert a == run(0, top_repo / 'b.csv')
    assert [r['prob'] for r in a] != [r['prob'] for r in run(1, top_repo / 'c.csv')]


def test_train_epochs_lowers_the_loss():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    model.loss = lambda logits, labels: torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    model.forward = lambda smiles, icdcodes, criteria: model.weight * torch.tensor([[float(s)] for s in smiles])
    batches = [(['a', 'b'], torch.tensor([1.0, 0.0]), ['1', '-1'], [None] * 2, [None] * 2)] * 4
    losses = TH.train_epochs(model, batches, torch.optim.SGD(model.parameters(), lr=0.5), epochs=5)
    assert len(losses) == 5 and losses[-1] < losses[0]
    scored = TH.score_loader(model, batches[:1])
    assert [n for n, _ in scored] == ['a', 'b'] and scored[0][1] > scored[1][1]
