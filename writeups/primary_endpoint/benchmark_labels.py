"""What the benchmark labels record, for the paper: how TOP labels stopped trials, how far TOP's label, its estimate and
CTO's label agree with the posted primary result, and the size of every training set. Writes figdata/benchmark_labels.json.

    python writeups/primary_endpoint/benchmark_labels.py --hint_path clinical-trial-outcome-prediction/data/ \\
        --data_path CTTI/ --cto_path cto/ --records <as in RUNS.md>
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import registry_features as RF  # noqa: E402
import registry_model as RM  # noqa: E402

STOPPED = ['TERMINATED', 'WITHDRAWN', 'SUSPENDED']


def size(d):
    return {'records': len(d), 'trials': int(d.nct_id.nunique())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--cto_path', required=True)
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', required=True)
    args = parser.parse_args()
    studies, top = RF.load_studies(args.data_path), RM.load_top(args.hint_path)
    votes = RM.cto_votes(args.cto_path, studies, args.cto_pattern)
    ids = set(RF.load_records(args.records).index)
    top_ids = set(top.nct_id) | RM.top_test_ids(args.hint_path)
    rows = RM.training_rows(top, votes, ids, top_ids)
    rows['no_votes'] = RM.training_rows(top, votes, ids, top_ids, ['pvalues']).y
    rows['status'] = rows.nct_id.map(studies.drop_duplicates('nct_id').set_index('nct_id').overall_status).str.upper()
    in_top, outside = rows[rows.source == 'top'], rows[rows.source == 'pool']
    out = {'top': size(in_top), 'extended_top': size(rows), 'extended_top_estimated': size(outside),
           'extended_top_completed': size(rows[rows.status == 'COMPLETED']), 'cto': size(rows[rows.y_cto.notna()])}
    # how TOP labels the trials that stopped: over records, and over distinct trials with their first record
    for name, d in [('records', in_top), ('trials', in_top.drop_duplicates('nct_id'))]:
        stopped, failed = d.status.isin(STOPPED), d.y == 0
        out[f'top_failures_{name}'] = {
            'stopped': int(stopped.sum()), 'stopped_labeled_failure': int((stopped & failed).sum()),
            'failures': int(failed.sum()), 'failures_completed': int((failed & (d.status == 'COMPLETED')).sum())}
    # CTO's released label (pred_proba above 0.5) against the trial's status, over every entry CTO labels, and the
    # probability of the completed ones with and without a significant primary p-value
    status = votes.overall_status.str.upper()
    done = votes[(status == 'COMPLETED') & votes.pred_proba.notna()]
    out['cto_probability_completed'] = {
        name: {'n': len(d), 'equal_to_1': int((d.pred_proba == 1).sum()), 'median': float(d.pred_proba.median()),
               'above_075': int((d.pred_proba > 0.75).sum())}
        for name, d in [('significant', done[done.pvalues == 1]), ('not_significant', done[done.pvalues == 0]),
                        ('no_pvalue', done[~done.pvalues.isin([0, 1])])]}
    out['cto_label_by_status'] = {f'{k}_{name}': int((m & ((votes.pred_proba > 0.5) == v)).sum())
                                  for k, m in [('completed', status == 'COMPLETED'), ('stopped', status.isin(STOPPED))]
                                  for name, v in [('success', True), ('failure', False)]}
    vote = votes.drop_duplicates('nct_id').set_index('nct_id').pvalues.reindex(outside.nct_id)
    out['estimated_with_pvalue_vote'] = float((vote.notna() & (vote != -1)).mean())
    # the endpoint trials: agreement of each benchmark label with the endpoint label, on one record per trial
    label = pd.read_csv(ROOT / 'primary_endpoint' / 'trials' / 'endpoint_train.csv').drop_duplicates('nct_id')
    d = rows.drop_duplicates('nct_id').merge(label[['nct_id', 'label']], on='nct_id')
    d['cto_075'] = RM.cto_label(votes, d.nct_id, d.phase, 0.75)
    t, o = d[d.source == 'top'], d[d.source == 'pool']

    def agree(e, column):
        e = e[e[column].notna()]
        return float(((e[column] >= 0.5) == (e.label == 1)).mean())
    out |= {'endpoint_trials': len(d), 'endpoint_in_top': len(t), 'endpoint_outside': len(o),
            'significant': float(d.label.mean()), 'significant_in_top': float(t.label.mean()),
            'significant_outside': float(o.label.mean()), 'completed': float((d.status == 'COMPLETED').mean()),
            'top_in_top': agree(t, 'y'), 'estimate_outside': agree(o, 'no_votes'),
            'estimate_with_pvalues_outside': agree(o, 'y'), 'cto_in_top': agree(t, 'y_cto'),
            'cto_outside': agree(o, 'y_cto'), 'cto_075_in_top': agree(t, 'cto_075'), 'cto_075_outside': agree(o, 'cto_075'), 'estimate_calls_success': float((o.no_votes >= 0.5).mean()),
            'cto_calls_success': float((o.y_cto.dropna() >= 0.5).mean())}
    with open(HERE / 'figdata' / 'benchmark_labels.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
