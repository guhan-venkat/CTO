"""Build the trial lists in trials/ from released inputs, the ClinicalTrials.gov API and held_out_earlier.csv.

Each list labels its trials with endpoint_labels.py's rule and writes its variants (label_superiority, label_first) and
n_analyses next to the label. Results are cached per trial in --cache_dir, so later runs only fetch new trials, and a
fetch that keeps failing stops the build instead of shrinking the list.

    # endpoint_train.csv: TOP's training and validation trials, plus CTO trials outside TOP that started before 2014,
    # that have a registry record, posted results in the CTTI snapshot and a primary p-value
    python primary_endpoint/build_trial_lists.py train --hint_path clinical-trial-outcome-prediction/data/ \\
        --data_path CTTI/ --cto_path cto/ --records records.jsonl --cache_dir ctgov_results/ \\
        --save_path primary_endpoint/trials/endpoint_train.csv

    # endpoint_dev.csv: CTO trials outside TOP that started in 2014 or later, with a record, posted results in the
    # CTTI snapshot and a primary p-value, leaving out the trials of an earlier fresh set (set F26 in held_out_earlier)
    python primary_endpoint/build_trial_lists.py dev ... --held_out primary_endpoint/trials/held_out_earlier.csv \\
        --save_path primary_endpoint/trials/endpoint_dev.csv

    # endpoint_fresh.csv: endpoint_labels.py's fresh set for results first posted from 2024-10-03 to 2026-10-30,
    # leaving out every TOP trial, every training-pool trial, the dev trials, CTO's human-labeled trials and every set
    # in held_out_earlier
    python primary_endpoint/build_trial_lists.py fresh --hint_path clinical-trial-outcome-prediction/data/ \\
        --data_path CTTI/ --cto_path cto/ --gold_path human_labels_2020_2024.csv \\
        --held_out primary_endpoint/trials/held_out_earlier.csv --dev primary_endpoint/trials/endpoint_dev.csv \\
        --results_posted_after 2024-10-02 --results_posted_until 2026-10-30 --records_path fresh_records.jsonl \\
        --save_path primary_endpoint/trials/endpoint_fresh.csv

    # human_labeled.csv: CTO's human-labeled trials that no model here trains on (not in TOP, not started before 2014),
    # single phase I-III, with a record, with CTO's human label and, where the trial has one, the endpoint label
    python primary_endpoint/build_trial_lists.py human ... --gold_path human_labels_2020_2024.csv \\
        --save_path primary_endpoint/trials/human_labeled.csv

    # hint_readable for the dev, fresh and human-labeled lists (1 if hint_inputs.py can build the trial's HINT row)
    python primary_endpoint/build_trial_lists.py readable --hint_path clinical-trial-outcome-prediction/data/ \\
        --records records.jsonl fresh_records.jsonl --lists primary_endpoint/trials/endpoint_dev.csv \\
        primary_endpoint/trials/endpoint_fresh.csv primary_endpoint/trials/human_labeled.csv

The dev, fresh and human-labeled lists also get cto_label, CTO's released label for that trial and phase (pred_proba
above 0.5 in phase{1,2,3}_CTO_rf.csv), where CTO has one; the dev and fresh lists need --cto_path for it.
"""
import argparse
import json
import sys

import pandas as pd

import endpoint_labels as EL
import hint_inputs as HI
import registry_features as RF
import registry_model as RM

PHASE_NAME = {'PHASE1': 'I', 'PHASE2': 'II', 'PHASE3': 'III'}


def label(ids, cache_dir):
    df, failed = EL.label_trials(sorted(ids), cache_dir)
    if failed:
        sys.exit(f'{len(failed)} trials could not be fetched (first: {", ".join(failed[:5])}); nothing written. '
                 'Rerun to retry them.')
    return df


def posted_dates(studies):
    return studies.drop_duplicates('nct_id').set_index('nct_id').results_first_submitted_date


def train_list(top, test_ids, votes, studies, record_ids, cache_dir):
    """Training trials with a primary p-value, and the date their results were first submitted."""
    universe = (set(votes.nct_id[votes.start_date < RM.POOL_BEFORE]) | set(top.nct_id)) - test_ids
    posted = posted_dates(studies)
    ids = {n for n in universe & record_ids if pd.notna(posted.get(n))}
    df = label(ids, cache_dir)
    df.insert(1, 'results_first_submitted', posted.reindex(df.nct_id).dt.date.values)
    return df


def dev_list(top_ids, votes, studies, record_ids, held_out, cache_dir):
    """Post-2014 CTO trials outside TOP with results in the snapshot; the phase is the first CTO file listing them."""
    q = votes.drop_duplicates('nct_id')
    q = q[(q.start_date >= RM.POOL_BEFORE) & q.nct_id.isin(record_ids) & ~q.nct_id.isin(top_ids)
          & ~q.nct_id.isin(held_out)]
    q = q[posted_dates(studies).reindex(q.nct_id).notna().values]
    df = label(set(q.nct_id), cache_dir)
    info = q.set_index('nct_id')
    df.insert(1, 'phase', info.cto_phase.reindex(df.nct_id).map(RM.PHASE_NAME).values)
    df.insert(2, 'start', info.start_date.reindex(df.nct_id).dt.date.values)
    return df.sort_values('nct_id').reset_index(drop=True)


def human_list(gold, top_ids, votes, studies, record_ids, cache_dir):
    """CTO's human-labeled trials no model here trains on: not in TOP, started in 2014 or later (training trials
    started before), single phase I-III, with a record. Keeps every trial; the endpoint label where there is one."""
    g = gold.drop_duplicates('nct_id').copy()
    g['phase'] = g.phase.map(PHASE_NAME)
    g['start'] = pd.to_datetime(g.start_date, errors='coerce')
    g = g[g.phase.notna() & (g.start >= RM.POOL_BEFORE) & ~g.nct_id.isin(top_ids) & g.nct_id.isin(record_ids)]
    out = pd.DataFrame({'nct_id': g.nct_id.values, 'phase': g.phase.values, 'start': g.start.dt.date.values,
                        'human_label': g['labels'].astype(int).values,
                        'completed': g.overall_status.str.upper().eq('COMPLETED').astype(int).values})
    posted = posted_dates(studies)
    with_results = {n for n in out.nct_id if pd.notna(posted.get(n))}
    labels = label(with_results, cache_dir) if with_results else pd.DataFrame(columns=['nct_id'] + EL.LABEL_COLUMNS)
    out = out.merge(labels, on='nct_id', how='left')
    for c in ['label', 'label_superiority', 'label_first']:
        out[c] = out[c].astype('Int64')
    return out.sort_values('nct_id').reset_index(drop=True)


def add_cto_label(df, votes):
    df['cto_label'] = pd.array(RM.cto_label(votes, df.nct_id, df.phase), dtype='float').astype('Int64')
    return df


def hint_readable(df, records, d2i, smiles_of):
    return [int(n in records and HI.record_row(records[n], 0, p, d2i, smiles_of) is not None)
            for n, p in zip(df.nct_id, df.phase)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('list', choices=['train', 'dev', 'fresh', 'human', 'readable'])
    parser.add_argument('--hint_path', required=True, help='data/ folder of the TOP repository')
    parser.add_argument('--data_path', help='CTTI (AACT) tables (train, dev, human)')
    parser.add_argument('--cto_path', help='folder with the released phase{1,2,3}_CTO_rf.csv')
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', help='JSONL files of ClinicalTrials.gov v2 records')
    parser.add_argument('--cache_dir', default='ctgov_results', help='per-trial cache of fetched results')
    parser.add_argument('--held_out', help='held_out_earlier.csv (dev, fresh)')
    parser.add_argument('--gold_path', help="CTO's human_labels_2020_2024.csv (fresh, human)")
    parser.add_argument('--dev', help='endpoint_dev.csv, left out of the fresh set (fresh)')
    parser.add_argument('--results_posted_after', default='2024-10-02', help='(fresh)')
    parser.add_argument('--results_posted_until', default='2026-10-30', help='(fresh)')
    parser.add_argument('--min_start', default='2014-01-01', help='(fresh)')
    parser.add_argument('--records_path', help='JSONL for the fresh set\'s records, results removed (fresh)')
    parser.add_argument('--lists', nargs='+', help='lists to add hint_readable to, in place (readable)')
    parser.add_argument('--pubchem_cache', default='pubchem_smiles.json', help='(readable)')
    parser.add_argument('--save_path', help='output CSV (train, dev, fresh, human)')
    args = parser.parse_args(argv)

    top = RM.load_top(args.hint_path)
    test_ids = RM.top_test_ids(args.hint_path)
    top_ids = set(top.nct_id) | test_ids

    if args.list == 'readable':
        lists = {p: pd.read_csv(p) for p in args.lists}
        wanted = set().union(*(set(df.nct_id) for df in lists.values()))
        records = HI.read_records(args.records, wanted)
        d2i, smiles_of = HI.disease_to_icd(args.hint_path), HI.PubChem(args.pubchem_cache)
        flags = {p: hint_readable(df, records, d2i, smiles_of) for p, df in lists.items()}
        smiles_of.save()
        if smiles_of.failed:
            sys.exit(f'PubChem lookups failed for {len(smiles_of.failed)} names; nothing written. Rerun to retry.')
        for p, df in lists.items():
            df['hint_readable'] = flags[p]
            df.to_csv(p, index=False)
            print(f'{p}: {sum(flags[p])} of {len(df)} trials HINT-readable')
        return

    if not args.save_path:
        parser.error(f'{args.list} needs --save_path')
    held_out = pd.read_csv(args.held_out) if args.held_out else pd.DataFrame(columns=['nct_id', 'set'])
    votes = RM.cto_votes(args.cto_path, RF.load_studies(args.data_path) if args.data_path else
                         pd.DataFrame(columns=['nct_id', 'overall_status', 'why_stopped',
                                               'results_first_submitted_date', 'start_date']),
                         args.cto_pattern) if args.cto_path else None

    if args.list == 'fresh':
        if not (args.gold_path and args.dev and votes is not None and args.data_path):
            parser.error('fresh needs --gold_path, --dev, --data_path and --cto_path')
        # The fresh set's start date comes from the API, the training pool's from CTTI; a trial the two disagree on
        # could be in both, so every pool trial is left out explicitly.
        pool = set(votes.nct_id[votes.start_date < RM.POOL_BEFORE])
        exclude = (top_ids | pool | set(pd.read_csv(args.dev).nct_id) | set(pd.read_csv(args.gold_path).nct_id)
                   | set(held_out.nct_id))
        studies = EL.search_studies(EL.fresh_query(args.results_posted_after, args.results_posted_until))
        df, records = EL.fresh_set(studies, exclude, args.min_start)
        if args.records_path:
            with open(args.records_path, 'w') as f:
                for r in records:
                    f.write(json.dumps(r) + '\n')
        print(f'{len(studies)} trials found, {len(df)} kept with a primary p-value: {df.phase.value_counts().to_dict()}')
        if votes is not None:
            df = add_cto_label(df, votes)
        df.to_csv(args.save_path, index=False)
        return

    if not (args.data_path and args.cto_path and args.records):
        parser.error(f'{args.list} needs --data_path, --cto_path and --records')
    studies = RF.load_studies(args.data_path)
    record_ids = RF.record_ids(args.records)
    if args.list == 'train':
        df = train_list(top, test_ids, votes, studies, record_ids, args.cache_dir)
    elif args.list == 'dev':
        df = add_cto_label(dev_list(top_ids, votes, studies, record_ids, set(held_out.nct_id[held_out.set == 'F26']),
                                    args.cache_dir), votes)
    else:
        if not args.gold_path:
            parser.error('human needs --gold_path')
        df = add_cto_label(human_list(pd.read_csv(args.gold_path, low_memory=False), top_ids, votes, studies,
                                      record_ids, args.cache_dir), votes)
    df.to_csv(args.save_path, index=False)
    print(f'{args.save_path}: {len(df)} trials')


if __name__ == '__main__':
    main()
