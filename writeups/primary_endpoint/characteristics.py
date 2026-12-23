"""What the trials of each training and test set look like: phase, start year, design, sponsor, intervention, condition,
status and the share of successes. Writes figdata/characteristics.json. It loads the same data as learners.py.

    python writeups/primary_endpoint/characteristics.py --hint_path clinical-trial-outcome-prediction/data/ \\
        --data_path CTTI/ --cto_path cto/ --records <as in RUNS.md>
"""
import argparse
import json

import numpy as np
import pandas as pd

import learners as L
import make_results as M

FIELDS = {'randomized': 'allocation_RANDOMIZED', 'single_group': 'model_SINGLE_GROUP', 'open_label': 'masking_NONE',
          'industry': 'src_INDUSTRY', 'biologic': 'iv_BIOLOGICAL', 'placebo': 'arm_placebo'}


def describe(rows, label):
    """Percentages over the rows of one set, and the quartiles of the start year."""
    year = rows.start.dt.year.dropna()
    return {'trials': len(rows), 'success': float(np.mean(label)) if label is not None else None,
            **{f'phase_{p}': float((rows.phase == k).mean()) for p, k in [('I', 1), ('II', 2), ('III', 3)]},
            'start_year': [int(x) for x in np.percentile(year, [25, 50, 75])] if len(year) else None,
            'no_start_date': int(rows.start.isna().sum()), 'completed': float((rows.status == 'COMPLETED').mean()),
            'oncology': float(rows.oncology.mean()), **{k: float(rows[v].mean()) for k, v in FIELDS.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ['hint_path', 'data_path', 'cto_path']:
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--cto_pattern', default='phase{}_CTO_rf.csv')
    parser.add_argument('--records', nargs='+', required=True)
    args = parser.parse_args()
    args.snapshot_records = None
    L.load(args)
    D, facts = L.D, pd.read_csv(M.PRED / 'trial_facts.csv.gz').drop_duplicates('nct_id').set_index('nct_id')
    studies = L.RF.load_studies(args.data_path).drop_duplicates('nct_id').set_index('nct_id').reindex(D['ids'])
    status = facts.status.reindex(D['ids']).where(lambda s: s.notna(), studies.overall_status)
    rows = D['X'].assign(start=studies.start_date.values, status=status.astype(str).str.upper().str.replace(' ', '_').values,
                         oncology=D['channels']['cond'].str.contains(r'\bNeoplasms\b').values)
    out = {}
    for name, arm in [('CTO', 'cto_prob'), ('TOP', 'top'), ('Extended TOP', 'extended_top'), ('Posted results', 'endpoint')]:
        y, _, use = D['arms'][arm]
        out[name] = describe(rows[use], y[use])
    score = D['score'].reset_index(drop=True)
    scored = rows[D['scored']].reset_index(drop=True)
    before, running = M.snapshot_groups()
    fresh, dev, human = (pd.read_csv(L.TRIALS / f'{f}.csv') for f in L.LISTS.values())
    unlabeled = set(human.nct_id[(human.completed == 1) & human.label.isna()])
    for name, key, lst, column, trials in [
            ('Test', 'fresh', fresh, 'label', None), ('Test, archived records', 'fresh', fresh, 'label', before),
            ('Under way in October 2024', 'fresh', fresh, 'label', running), ('Development', 'dev', dev, 'label', None),
            ('Human-labeled', 'human', human, 'human_label', None),
            ('Human-labeled completed', 'human', human, 'human_label', unlabeled)]:
        use = (score.list == key) & (score.nct_id.isin(trials) if trials is not None else True)
        y = score[use].merge(lst[['nct_id', 'phase', column]], on=['nct_id', 'phase'], how='left')[column]
        out[name] = describe(scored[use.values], y)
    with open(M.HERE / 'figdata' / 'characteristics.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(pd.DataFrame(out).to_string())


if __name__ == '__main__':
    main()
