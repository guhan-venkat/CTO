"""ClinicalTrials.gov v2-style records of the fresh trials as they stood in the CTTI (AACT) snapshot of October 2024, for
scoring them from what the registry said before their results were posted. Pass the output first in registry_model.py's
--records, since a trial in several files keeps its first record.

    python writeups/primary_endpoint/snapshot_records.py CTTI/ snapshot_fresh.jsonl <JSONL files of current records>

Also writes predictions/snapshot_dates.csv: each trial's primary completion date in the snapshot, the date its results
were first posted if that was before the snapshot was taken, and whether the current record still lists the same primary
outcomes (the same names, ignoring order, case and spacing).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

TRIALS = Path(__file__).resolve().parents[2] / 'primary_endpoint' / 'trials' / 'endpoint_fresh.csv'
TABLES = ['studies', 'designs', 'design_groups', 'design_outcomes', 'eligibilities', 'brief_summaries',
          'detailed_descriptions', 'keywords', 'browse_conditions', 'browse_interventions', 'interventions', 'sponsors',
          'conditions']
MASKED = {'subject_masked': 'PARTICIPANT', 'caregiver_masked': 'CARE_PROVIDER', 'investigator_masked': 'INVESTIGATOR',
          'outcomes_assessor_masked': 'OUTCOMES_ASSESSOR'}


def read_table(path, ids):
    """Rows of the trials in ids, by trial, in the order they were entered."""
    csv.field_size_limit(10 ** 9)
    out = defaultdict(list)
    with open(path, encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f, delimiter='|'):
            if r['nct_id'] in ids:
                out[r['nct_id']].append(r)
    for rows in out.values():
        rows.sort(key=lambda r: int(r['id']) if (r.get('id') or '').isdigit() else 0)
    return out


def text(s):
    """The export writes line breaks as ~."""
    return (s or '').replace('~', '\n').strip()


def true(s):
    return (s or '').lower() in ('t', 'true')


def record(nct_id, tables):
    """A v2-style record with the fields registry_features.parse_record reads."""
    def rows(name):
        return tables[name].get(nct_id, [])

    def one(name):
        return (rows(name) or [{}])[0]

    def mesh(name, kind):
        return [{'term': r['mesh_term']} for r in rows(name) if r['mesh_type'] == kind]

    def outcomes(kind):
        return [{'measure': text(o['measure']), 'description': text(o['description']),
                 'timeFrame': text(o['time_frame'])} for o in rows('design_outcomes') if o['outcome_type'].lower() == kind]

    study, design, eligibility = one('studies'), one('designs'), one('eligibilities')
    info = {'allocation': design.get('allocation'), 'interventionModel': design.get('intervention_model'),
            'primaryPurpose': design.get('primary_purpose')}
    info = {k: v for k, v in info.items() if v}
    info['maskingInfo'] = {'masking': design.get('masking') or 'NA',
                           'whoMasked': [w for k, w in MASKED.items() if true(design.get(k))]}
    return {
        'protocolSection': {
            'identificationModule': {'nctId': nct_id, 'officialTitle': text(study.get('official_title')),
                                     'briefTitle': text(study.get('brief_title'))},
            'designModule': {'designInfo': info},
            'armsInterventionsModule': {
                'armGroups': [{'type': g['group_type'], 'description': text(g['description'])}
                              for g in rows('design_groups')],
                'interventions': [{'type': i['intervention_type'], 'name': text(i['name']),
                                   'description': text(i['description'])} for i in rows('interventions')]},
            'outcomesModule': {'primaryOutcomes': outcomes('primary'), 'secondaryOutcomes': outcomes('secondary')},
            'eligibilityModule': {
                'sex': eligibility.get('gender') or 'NA', 'healthyVolunteers': true(eligibility.get('healthy_volunteers')),
                'minimumAge': eligibility.get('minimum_age'), 'maximumAge': eligibility.get('maximum_age'),
                'eligibilityCriteria': text(eligibility.get('criteria'))},
            'sponsorCollaboratorsModule': {'collaborators': [{'class': s['agency_class']} for s in rows('sponsors')
                                                             if s['lead_or_collaborator'] == 'collaborator']},
            'descriptionModule': {'briefSummary': text(one('brief_summaries').get('description')),
                                  'detailedDescription': text(one('detailed_descriptions').get('description'))},
            'conditionsModule': {'conditions': [text(c['name']) for c in rows('conditions')],
                                 'keywords': [text(k['name']) for k in rows('keywords')]}},
        'derivedSection': {
            'conditionBrowseModule': {'meshes': mesh('browse_conditions', 'mesh-list'),
                                      'ancestors': mesh('browse_conditions', 'mesh-ancestor')},
            'interventionBrowseModule': {'meshes': mesh('browse_interventions', 'mesh-list'),
                                         'ancestors': mesh('browse_interventions', 'mesh-ancestor')}}}


def primary_outcomes(study):
    outcomes = study['protocolSection'].get('outcomesModule', {}).get('primaryOutcomes', [])
    return sorted(' '.join(o['measure'].lower().split()) for o in outcomes)


def main():
    folder, path, current = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    with open(TRIALS, newline='') as f:
        ids = {r['nct_id'] for r in csv.DictReader(f)}
    tables = {name: read_table(folder / f'{name}.txt', ids) for name in TABLES}
    now = {}
    for file in current:
        with open(file) as f:
            for study in map(json.loads, f):
                nct_id = study['protocolSection']['identificationModule']['nctId']
                if nct_id in ids:
                    now.setdefault(nct_id, primary_outcomes(study))
    with open(path, 'w') as f:
        for nct_id in sorted(tables['studies']):
            f.write(json.dumps(record(nct_id, tables)) + '\n')
    with open(Path(__file__).parent / 'predictions' / 'snapshot_dates.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['nct_id', 'primary_completion_date', 'results_first_posted_date', 'same_primary_outcomes'])
        for n in sorted(tables['studies']):
            s = tables['studies'][n][0]
            same = '' if n not in now else int(now[n] == primary_outcomes(record(n, tables)))
            w.writerow([n, s['primary_completion_date'], s['results_first_posted_date'], same])
    print(f'{len(tables["studies"])} of {len(ids)} trials are in the snapshot')


if __name__ == '__main__':
    main()
