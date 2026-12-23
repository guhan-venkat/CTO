"""Facts about the fresh and development trials that the paper's checks use and the trial lists do not hold: status,
allocation, lead sponsor, primary completion date, the type of the analysis that decides the label, and the label if
every primary outcome with a p-value has to pass. Read from ClinicalTrials.gov (about 45 requests) and written to
predictions/trial_facts.csv.gz. Records can change after a trial list was built; the script prints how many labels
would differ today.

    python writeups/primary_endpoint/trial_facts.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'primary_endpoint'))
import endpoint_labels as EL  # noqa: E402

FIELDS = ('protocolSection.identificationModule.nctId,protocolSection.statusModule,'
          'protocolSection.sponsorCollaboratorsModule.leadSponsor,protocolSection.designModule.designInfo,'
          'resultsSection.outcomeMeasuresModule')


def facts(study):
    p = study['protocolSection']
    status, sponsor = p.get('statusModule', {}), p.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {})
    tested = [o for o in EL._primary_outcomes(study) if EL._p_values(o)]
    row = {'nct_id': p['identificationModule']['nctId'], 'status': status.get('overallStatus'),
           'allocation': p.get('designModule', {}).get('designInfo', {}).get('allocation'),
           'sponsor': sponsor.get('name'), 'sponsor_class': sponsor.get('class'),
           'primary_completion': status.get('primaryCompletionDateStruct', {}).get('date'),
           'label_today': EL.endpoint_label(EL.primary_endpoint_p(study)), 'tested_primary_outcomes': len(tested)}
    if tested:
        ps = [(EL.parse_p_value(a.get('pValue')), a) for a in tested[0]['analyses']]
        deciding = min((x for x in ps if x[0] is not None), key=lambda x: x[0])[1]
        row |= {'analysis_type': deciding.get('nonInferiorityType'), 'analysis_groups': len(deciding.get('groupIds', [])),
                'label_all_primary': int(all(min(EL._p_values(o)) < EL.ALPHA for o in tested))}
    return row


def main():
    lists = {n: pd.read_csv(ROOT / 'primary_endpoint' / 'trials' / f'endpoint_{n}.csv') for n in ['fresh', 'dev']}
    ids = sorted(set(pd.concat(lists.values()).nct_id))
    chunks = [ids[i:i + 100] for i in range(0, len(ids), 100)]
    with ThreadPoolExecutor(3) as pool:
        pages = list(pool.map(lambda c: EL._get({'filter.ids': '|'.join(c), 'pageSize': 100, 'fields': FIELDS}), chunks))
    d = pd.DataFrame([facts(s) for page in pages for s in page['studies']]).sort_values('nct_id')
    missing = set(ids) - set(d.nct_id)
    if missing:
        raise SystemExit(f'{len(missing)} trials not returned (first: {sorted(missing)[:5]})')
    for name, lst in lists.items():
        m = lst.merge(d, on='nct_id')
        print(f'{name}: {len(m)} trials, {(m.label != m.label_today).sum()} would have a different label today')
    d.drop(columns='label_today').to_csv(HERE / 'predictions' / 'trial_facts.csv.gz', index=False)


if __name__ == '__main__':
    main()
