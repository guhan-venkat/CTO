"""Train PyTrial's SPOT on a set of HINT-format files and score other files with it.

SPOT (https://github.com/RyanWangZf/PyTrial) groups trials into topics by k-means on Trial2Vec embeddings and reads each
topic's trials in order of year. Settings are those of baselines/run_spot.py: one model for all phases, 50 topics, 10
epochs, learning rate 1e-3, no weight decay, and the checkpoint with the best PR-AUC on held-out trials, here a random
tenth of the training trials. One run is one seed; average the predictions of several seeds.

    python primary_endpoint/train_spot.py --pytrial PyTrial/ --train 'hint_endpoint/phase_*_train.csv' \\
        --score 'hint_endpoint/fresh_phase_*.csv' 'hint_endpoint/dev_phase_*.csv' --fields fields.csv \\
        --trial2vec trial2vec.npz --seed 0 --save_path spot_endpoint_s0.csv

--fields is a CSV with nct_id, title and date (first submitted) for every trial, and --trial2vec an npz file with the
arrays ids and emb. Trial2Vec's released table stops in 2022, so trials posted since have to be embedded with its
released model; embed all trials the same way. The criteria are embedded by PyTrial itself (Bio_ClinicalBERT).

A scored trial is read together with the other trials of its topic, including others being scored, as SPOT is designed
to do. Their labels are never an input.
"""
import argparse
import glob
import os
import sys
import types

import numpy as np
import pandas as pd

COLUMNS = ['nctid', 'status', 'why_stop', 'label', 'phase', 'diseases', 'icdcodes', 'drugs', 'smiless', 'criteria']


def read_trials(patterns, fields):
    """HINT-format files as one table with each trial's title and first-submitted date, one row per trial."""
    paths = sorted(p for pattern in patterns for p in glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f'no file matches {patterns}')
    d = pd.concat([pd.read_csv(p)[COLUMNS] for p in paths], ignore_index=True).drop_duplicates('nctid')
    f = fields.rename(columns={'nct_id': 'nctid', 'date': 'study_first_submitted_date'})
    d = d.merge(f[['nctid', 'title', 'study_first_submitted_date']], on='nctid', how='left')
    known = d.title.notna() & d.study_first_submitted_date.notna()
    if not known.all():
        print(f'{(~known).sum()} trials without a registry title or date are left out')
    d['criteria'] = d.criteria.astype(object).where(d.criteria.notna(), '')
    return d[known].reset_index(drop=True)


def hold_out(d, share=0.1, seed=0):
    """Split off a random share of the trials to choose the checkpoint."""
    held = np.zeros(len(d), dtype=bool)
    held[np.random.default_rng(seed).choice(len(d), int(round(share * len(d))), replace=False)] = True
    return d[~held].reset_index(drop=True), d[held].reset_index(drop=True)


def stand_in(name):
    """An empty module whose attributes are empty classes, for an import that is never used."""
    def attribute(attr):
        if attr.startswith('__'):
            raise AttributeError(attr)
        return type(attr, (), {})
    module = types.ModuleType(name)
    module.__getattr__, module.__path__ = attribute, []
    return module


def import_spot(pytrial, embeddings):
    """PyTrial's SPOT, with the topic vectors given and without packages only its other tasks use."""
    trial2vec = types.ModuleType('trial2vec')
    trial2vec.Trial2Vec, trial2vec.download_embedding = None, lambda: embeddings
    sys.modules['trial2vec'] = trial2vec
    for name in ['rdt', 'rdt.hyper_transformer', 'rdt.errors', 'rdt.transformers', 'rdt.transformers.numerical',
                 'rdt.transformers.categorical']:
        sys.modules.setdefault(name, stand_in(name))
    sys.path.insert(0, pytrial)
    from pytrial import manual_seed
    from pytrial.tasks.trial_outcome.data import TrialOutcomeDataset
    from pytrial.tasks.trial_outcome.spot import SPOT
    return SPOT, TrialOutcomeDataset, manual_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pytrial', required=True, help='checkout of PyTrial')
    parser.add_argument('--train', nargs='+', required=True, help='globs of the training files')
    parser.add_argument('--score', nargs='+', required=True, help='globs of the files to score, one set per glob')
    parser.add_argument('--fields', required=True)
    parser.add_argument('--trial2vec', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoints', default='spot_checkpoints')
    parser.add_argument('--save_path', required=True)
    args = parser.parse_args()

    fields = pd.read_csv(args.fields)
    table = np.load(args.trial2vec)
    embeddings = dict(zip(table['ids'].tolist(), table['emb'].astype(np.float64)))
    train, valid = hold_out(read_trials(args.train, fields))
    sets = [read_trials([pattern], fields) for pattern in args.score]
    overlap = set(train.nctid).union(valid.nctid) & set().union(*(s.nctid for s in sets))
    if overlap:
        raise ValueError(f'{len(overlap)} scored trials are also training trials')
    print(f'{len(train)} trials to train on, {len(valid)} held out, {[len(s) for s in sets]} to score', flush=True)

    SPOT, TrialOutcomeDataset, manual_seed = import_spot(args.pytrial, embeddings)
    manual_seed(args.seed)
    model = SPOT(seed=args.seed, output_dir=os.path.join(args.checkpoints, f'seed{args.seed}'), learning_rate=1e-3,
                 weight_decay=0, epochs=args.epochs, device=args.device)
    model.fit(TrialOutcomeDataset(train), TrialOutcomeDataset(valid))
    out = []
    for s in sets:
        phase = s.set_index('nctid').phase
        # the label column is only carried along by PyTrial; blank it so that it cannot be used
        p = model.predict(TrialOutcomeDataset(s.assign(label=0)), target_trials=s.nctid.tolist())
        out.append(pd.DataFrame({'nct_id': p['nctid'], 'prob': np.asarray(p['pred']).ravel()}))
        out[-1]['phase'] = out[-1].nct_id.map(phase)
        if len(out[-1]) != len(s):
            raise ValueError(f'{len(s)} trials to score but {len(out[-1])} scores')
    pd.concat(out).assign(seed=args.seed)[['seed', 'nct_id', 'phase', 'prob']].to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
