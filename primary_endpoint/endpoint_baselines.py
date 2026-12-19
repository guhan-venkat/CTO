"""CTO's BioBERT baseline (baselines/biobert_trial_outcome.py) trained on TOP's label and on the endpoint label.

Each trial's text is the one baselines.py builds from TOP's files: phase, diseases, ICD codes, drugs and eligibility
criteria. TOP trials use TOP's rows; every other trial is built from its registry record the way hint_inputs.py builds
HINT rows (conditions, DRUG and BIOLOGICAL interventions other than placebo, ICD codes by exact disease-name match
against TOP's pairs, criteria), except that no SMILES string or ICD code is required, so every trial gets a text. Texts
are embedded with biobert_trial_outcome.py's get_bert_embeddings (mean of the last hidden layer, averaged over 512-token
chunks). Its three-layer MLP and training loop are then fit once per label:

- top: TOP's training and validation trials (one row per trial) with TOP's label;
- endpoint: the trials in endpoint_train.csv with the endpoint label.

biobert_trial_outcome.py picks the epoch with the lowest loss on its training trials; here the epoch is picked on a
random tenth of the training trials held out for it. One run is one seed; average several.

    python primary_endpoint/endpoint_baselines.py embed --hint_path clinical-trial-outcome-prediction/data/ \\
        --cto_path cto/ --records records.jsonl --endpoint_labels primary_endpoint/trials/endpoint_train.csv \\
        --score primary_endpoint/trials/endpoint_fresh.csv primary_endpoint/trials/endpoint_dev.csv \\
        --save_path biobert_texts.pkl
    for seed in 0 1 2; do
      python primary_endpoint/endpoint_baselines.py train --embeddings biobert_texts.pkl --seed $seed \\
          --save_dir biobert_preds/
    done
    # then: evaluate_endpoint.py --hint biobert_top='biobert_preds/top_s*.csv' biobert_endpoint='biobert_preds/endpoint_s*.csv'
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))

import biobert_trial_outcome as BB  # noqa: E402
import hint_inputs as HI  # noqa: E402
import registry_model as RM  # noqa: E402

MODEL = 'dmis-lab/biobert-base-cased-v1.2'
PHASE_TEXT = {'I': 'phase 1', 'II': 'phase 2', 'III': 'phase 3'}


def record_text(study, phase, d2i):
    """baselines.py's text for a trial built from its registry record."""
    p = study['protocolSection']
    interventions = p.get('armsInterventionsModule', {}).get('interventions', []) or []
    drugs = [i.get('name', '') for i in interventions if i.get('type') in ('DRUG', 'BIOLOGICAL')
             and not HI.NOT_A_DRUG.search(i.get('name', ''))]
    diseases = [c.lower().strip() for c in p.get('conditionsModule', {}).get('conditions', []) or []]
    icds = [d2i[d] for d in diseases if d in d2i]
    criteria = p.get('eligibilityModule', {}).get('eligibilityCriteria', '')
    return ' '.join([PHASE_TEXT[phase], str(diseases), str([str(x) for x in icds]), str(drugs), criteria])


def top_text(row):
    """baselines.py's text for a TOP row: phase, diseases, ICD codes, drugs and criteria as in TOP's file."""
    fields = [row[c] if isinstance(row[c], str) else '' for c in ['diseases', 'icdcodes', 'drugs', 'criteria']]
    return ' '.join([PHASE_TEXT[row['phase']]] + fields)


def trial_texts(top, endpoint, pool_phase, score, records, d2i):
    """One text per trial: TOP's row for TOP trials (load_top's frame, first row per trial), the registry record for
    the other endpoint-labeled training trials (phase: the first CTO file listing them) and for the scored trials.
    Columns nct_id, phase, text, top_label, endpoint_label (NaN where the trial has none) and scored."""
    rows = [{'nct_id': r['nct_id'], 'phase': r['phase'], 'text': top_text(r), 'top_label': float(r['label']),
             'scored': False} for r in top.drop_duplicates('nct_id').to_dict('records')]
    seen = {r['nct_id'] for r in rows}
    for n in endpoint.nct_id:
        if n not in seen and n in records and n in pool_phase:
            rows.append({'nct_id': n, 'phase': pool_phase[n], 'text': record_text(records[n], pool_phase[n], d2i),
                         'top_label': np.nan, 'scored': False})
            seen.add(n)
    for n, phase in zip(score.nct_id, score.phase):
        rows.append({'nct_id': n, 'phase': phase, 'text': record_text(records[n], phase, d2i), 'top_label': np.nan,
                     'scored': True})
    df = pd.DataFrame(rows)
    labels = endpoint.drop_duplicates('nct_id').set_index('nct_id').label
    df['endpoint_label'] = np.where(df.scored, np.nan, df.nct_id.map(labels).astype(float))
    return df


def split_valid(n, seed, share=0.1):
    """A random share of n training rows to pick the epoch on."""
    rng = np.random.default_rng(seed)
    valid = np.zeros(n, bool)
    valid[rng.choice(n, max(1, int(round(share * n))), replace=False)] = True
    return valid


def train_and_score(X_train, y_train, X_score, seed, device='cpu', epochs=BB.EPOCHS):
    """biobert_trial_outcome.py's MLP and training loop, with the epoch picked on a held-out tenth."""
    import torch
    BB.set_seed(seed)
    valid = split_valid(len(y_train), seed)
    t = lambda a: torch.tensor(a).float().to(device)  # noqa: E731
    model = BB.train_mlp(t(X_train[~valid]), t(y_train[~valid]), t(X_train[valid]), t(y_train[valid]), device,
                         epochs=epochs)
    return BB.predict(model, t(X_score)).ravel()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['embed', 'train'])
    parser.add_argument('--hint_path', help='data/ folder of the TOP repository (embed)')
    parser.add_argument('--cto_path', help='folder with the released phase{1,2,3}_CTO_rf.csv (embed)')
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', help='JSONL files of ClinicalTrials.gov v2 records (embed)')
    parser.add_argument('--endpoint_labels', help='endpoint_train.csv (embed)')
    parser.add_argument('--score', nargs='+', help='CSVs with nct_id and phase to score (embed)')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--save_path', help='embeddings pickle to write (embed)')
    parser.add_argument('--embeddings', help='embeddings pickle from the embed step (train)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=BB.EPOCHS)
    parser.add_argument('--save_dir', help='folder for top_s<seed>.csv and endpoint_s<seed>.csv (train)')
    args = parser.parse_args(argv)

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.step == 'embed':
        from transformers import AutoModel, AutoTokenizer
        top = RM.load_top(args.hint_path)
        endpoint = pd.read_csv(args.endpoint_labels)
        score = pd.concat([pd.read_csv(p, usecols=['nct_id', 'phase']) for p in args.score]).drop_duplicates('nct_id')
        votes = pd.concat([pd.read_csv(os.path.join(args.cto_path, args.cto_pattern.format(i)), usecols=['nct_id'])
                           .assign(phase=RM.PHASE_NAME[i]) for i in [1, 2, 3]])
        pool_phase = votes.drop_duplicates('nct_id').set_index('nct_id').phase.to_dict()
        records = HI.read_records(args.records, set(endpoint.nct_id) | set(score.nct_id))
        missing = sorted(set(score.nct_id) - set(records))
        if missing:
            sys.exit(f'{len(missing)} scored trials have no record (first: {", ".join(missing[:5])})')
        df = trial_texts(top, endpoint, pool_phase, score, records, HI.disease_to_icd(args.hint_path))
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model).to(device).eval()
        with torch.no_grad():
            df['embedding'] = [BB.get_bert_embeddings(t, tokenizer, model, device) for t in df.text]
        df.to_pickle(args.save_path)
        print(f'{len(df)} trials embedded: {df.top_label.notna().sum()} with TOP\'s label, '
              f'{df.endpoint_label.notna().sum()} with an endpoint label, {df.scored.sum()} to score')
        return

    df = pd.read_pickle(args.embeddings)
    X = np.stack(df.embedding.values).astype(np.float32)
    scored = df.scored.values
    os.makedirs(args.save_dir, exist_ok=True)
    for arm, column in [('top', 'top_label'), ('endpoint', 'endpoint_label')]:
        train = ~scored & df[column].notna().values
        prob = train_and_score(X[train], df[column].values[train], X[scored], args.seed, device, args.epochs)
        pd.DataFrame({'nct_id': df.nct_id.values[scored], 'phase': df.phase.values[scored], 'file': 'scored',
                      'prob': prob}).to_csv(os.path.join(args.save_dir, f'{arm}_s{args.seed}.csv'), index=False)
        print(f'{arm}: trained on {train.sum()} trials, scored {scored.sum()}')


if __name__ == '__main__':
    main()
