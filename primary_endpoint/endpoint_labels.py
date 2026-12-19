"""Primary-endpoint labels from the results trials post on ClinicalTrials.gov.

For each trial, take the first outcome listed as PRIMARY in resultsSection.outcomeMeasuresModule that reports at least
one analysis with a parseable p-value. The label is 1 if the smallest p-value among that outcome's analyses is below
0.05 and 0 otherwise. A p-value written as "<0.001" is read as just under 0.001, and one written as ">0.05" as not
significant; a lower bound under 0.05 (">0.01") cannot decide the label and is skipped. Trials that post no primary
p-value (many single-arm trials, for example) get no label.

Two variants of the rule are written next to it, to check how much the label depends on its choices:
- label_superiority: the same rule on superiority analyses only (nonInferiorityType SUPERIORITY, or the combined
  SUPERIORITY_OR_OTHER category that results entered before 2017 use), so non-inferiority and equivalence tests never
  decide the label;
- label_first: the first analysis with a p-value on that outcome instead of the smallest.
n_analyses is the number of analyses with a p-value on the outcome that decides the main label.

Label a list of trials (a CSV with an nct_id column):

    python primary_endpoint/endpoint_labels.py --trials trials.csv --cache_dir ctgov_results/ --save_path labels.csv

Build a fresh evaluation set: every Phase 1, 2 or 3 interventional drug or biologic trial whose results were first
posted after a date (and, with --results_posted_until, on or before another), keeping trials with a single phase that
started on or after --min_start and are not listed in --exclude. Records are written with the results section removed,
so features built from them cannot see the outcome:

    python primary_endpoint/endpoint_labels.py --results_posted_after 2024-10-02 --exclude used_trials.csv \\
        --records_path fresh_records.jsonl --save_path fresh_trials.csv

A request that keeps failing is never read as "no p-value": the trial is reported as a fetch failure and nothing is
written until a rerun fetches it (cached trials are not fetched again), unless --allow_fetch_failures is given.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

API = 'https://clinicaltrials.gov/api/v2/studies'
ALPHA = 0.05
PHASES = {'PHASE1': 'I', 'PHASE2': 'II', 'PHASE3': 'III'}
SUPERIORITY = {'SUPERIORITY', 'SUPERIORITY_OR_OTHER', 'SUPERIORITY_OR_OTHER_LEGACY'}
LABEL_COLUMNS = ['p_value', 'label', 'n_analyses', 'p_value_superiority', 'label_superiority', 'p_value_first',
                 'label_first']


class FetchError(RuntimeError):
    """ClinicalTrials.gov kept failing for a request (not a 404)."""


def parse_p_value(value, alpha=ALPHA):
    """The p-value in a reported string, or None.

    '<x' and '≤x' read as just under x, floored at 0. '>x' and '≥x' only bound p from below: with x at or above alpha
    they still say the test was not significant and read as x; with x below alpha ('>0.01') they cannot decide the label
    and give None. A decimal comma ('0,03') or a space after the decimal point ('0. 98') is read as a decimal point. A
    value outside [0, 1] gives None.
    """
    if value is None:
        return None
    s = str(value).strip().replace('≤', '<=').replace('≥', '>=').replace('＜', '<').replace('＞', '>')
    s = re.sub(r'(\d),(\d)', r'\1.\2', s)
    s = re.sub(r'(\d)\.\s+(\d)', r'\1.\2', s)
    m = re.search(r'(-?\d*\.?\d+(?:[eE][-+]?\d+)?)', s)
    if not m:
        return None
    x = float(m.group(1))
    if not 0 <= x <= 1:
        return None
    if '>' in s:
        return x if x >= alpha else None
    return max(x - 1e-12, 0.0) if '<' in s else x


def _primary_outcomes(study):
    module = ((study or {}).get('resultsSection', {}).get('outcomeMeasuresModule', {}) or {})
    return [o for o in module.get('outcomeMeasures', []) or [] if o.get('type') == 'PRIMARY']


def _p_values(outcome, superiority_only=False):
    analyses = outcome.get('analyses', []) or []
    if superiority_only:
        analyses = [a for a in analyses if a.get('nonInferiorityType') in SUPERIORITY]
    return [p for p in (parse_p_value(a.get('pValue')) for a in analyses) if p is not None]


def primary_endpoint_p(study, superiority_only=False, first=False):
    """Smallest p-value (or the first, with first=True) of the first PRIMARY outcome that reports one, or None."""
    for outcome in _primary_outcomes(study):
        ps = _p_values(outcome, superiority_only)
        if ps:
            return ps[0] if first else min(ps)
    return None


def n_analyses(study):
    """Number of analyses with a p-value on the outcome that decides the main label (0 if none)."""
    for outcome in _primary_outcomes(study):
        ps = _p_values(outcome)
        if ps:
            return len(ps)
    return 0


def endpoint_label(p, alpha=ALPHA):
    """1 if the primary endpoint was met (p < alpha), 0 if not, None without a p-value."""
    return None if p is None else int(p < alpha)


def label_fields(study):
    """The main label, its variants and their p-values for one study (None where the rule gives no label)."""
    p, p_sup, p_first = primary_endpoint_p(study), primary_endpoint_p(study, True), primary_endpoint_p(study, first=True)
    return {'p_value': p, 'label': endpoint_label(p), 'n_analyses': n_analyses(study),
            'p_value_superiority': p_sup, 'label_superiority': endpoint_label(p_sup),
            'p_value_first': p_first, 'label_first': endpoint_label(p_first)}


def _get(params, url=API, tries=5, timeout=120):
    """JSON of a GET request; None on a 404. Raises FetchError when every try fails."""
    import requests
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            last = f'HTTP {r.status_code}'
        except (requests.RequestException, ValueError) as e:
            last = repr(e)
        time.sleep(2 * (attempt + 1))
    raise FetchError(f'{url} failed {tries} times ({last})')


def fetch_results(nct_id, cache_dir):
    """The outcome-measures part of a trial's record, cached as <cache_dir>/<nct_id>.json; None if ClinicalTrials.gov
    has no such trial. Raises FetchError if the request keeps failing."""
    path = os.path.join(cache_dir, f'{nct_id}.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    study = _get({'fields': 'NCTId,OutcomeMeasuresModule'}, url=f'{API}/{nct_id}', tries=4, timeout=30)
    if study is not None:
        with open(path, 'w') as f:
            json.dump(study, f)
    return study


def label_trials(nct_ids, cache_dir, workers=6):
    """Labels for the trials in nct_ids that report a primary p-value, and the IDs whose fetch failed.

    The frame has nct_id and LABEL_COLUMNS; trials with no record (404) or no primary p-value are left out, and a
    trial whose request kept failing is listed in the second value instead, never read as unlabeled.
    """
    os.makedirs(cache_dir, exist_ok=True)

    def get(n):
        try:
            return fetch_results(n, cache_dir), None
        except FetchError as e:
            return None, str(e)

    with ThreadPoolExecutor(workers) as ex:
        fetched = list(ex.map(get, nct_ids))
    failed = [n for n, (_, error) in zip(nct_ids, fetched) if error]
    not_found = [n for n, (s, error) in zip(nct_ids, fetched) if s is None and not error]
    rows = [{'nct_id': n, **label_fields(s)} for n, (s, _) in zip(nct_ids, fetched) if s is not None]
    df = pd.DataFrame(rows, columns=['nct_id'] + LABEL_COLUMNS)
    df = df[df.p_value.notna()].reset_index(drop=True)
    for c in ['label', 'n_analyses']:
        df[c] = df[c].astype(int)
    for c in ['label_superiority', 'label_first']:
        df[c] = df[c].astype('Int64')
    print(f'{len(nct_ids)} trials: {len(df)} labeled, {len(nct_ids) - len(df) - len(not_found) - len(failed)} with no '
          f'primary p-value, {len(not_found)} not on ClinicalTrials.gov, {len(failed)} fetch failures', flush=True)
    return df, failed


def fresh_query(results_posted_after, results_posted_until=None):
    day_after = (pd.Timestamp(results_posted_after) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    until = pd.Timestamp(results_posted_until).strftime('%Y-%m-%d') if results_posted_until else 'MAX'
    return (f'AREA[ResultsFirstPostDate]RANGE[{day_after},{until}] AND AREA[Phase](PHASE1 OR PHASE2 OR PHASE3) AND '
            'AREA[InterventionType](DRUG OR BIOLOGICAL) AND AREA[StudyType]INTERVENTIONAL')


def search_studies(query):
    """Every full record matching a ClinicalTrials.gov advanced-search query."""
    studies, token = [], None
    while True:
        params = {'filter.advanced': query, 'pageSize': 1000, 'format': 'json'}
        if token:
            params['pageToken'] = token
        page = _get(params)
        if page is None:
            raise FetchError('ClinicalTrials.gov search returned 404; nothing was written')
        studies += page.get('studies', [])
        token = page.get('nextPageToken')
        if not token:
            return studies


def fresh_set(studies, exclude=(), min_start='2014-01-01'):
    """Labeled trials from search results, and their records without the results section."""
    exclude, min_start = set(exclude), pd.Timestamp(min_start)
    rows, records = [], []
    for s in studies:
        ps = s['protocolSection']
        nct_id = ps['identificationModule']['nctId']
        phases = ps.get('designModule', {}).get('phases', []) or []
        start = pd.to_datetime(ps.get('statusModule', {}).get('startDateStruct', {}).get('date'), errors='coerce')
        if nct_id in exclude or len(phases) != 1 or phases[0] not in PHASES or pd.isna(start) or start < min_start:
            continue
        fields = label_fields(s)
        if fields['p_value'] is None:
            continue
        rows.append({'nct_id': nct_id, 'phase': PHASES[phases[0]], 'start': start.date(), **fields})
        records.append({k: v for k, v in s.items() if k != 'resultsSection'})
    df = pd.DataFrame(rows, columns=['nct_id', 'phase', 'start'] + LABEL_COLUMNS)
    for c in ['label_superiority', 'label_first']:
        df[c] = df[c].astype('Int64')
    return df, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', help='CSV with an nct_id column: label these trials')
    parser.add_argument('--cache_dir', default='ctgov_results', help='per-trial cache of fetched results')
    parser.add_argument('--allow_fetch_failures', action='store_true',
                        help='write the labels even if some trials could not be fetched (they are left out)')
    parser.add_argument('--results_posted_after', help='build a fresh set of trials whose results were first posted '
                                                       'after this date (YYYY-MM-DD)')
    parser.add_argument('--results_posted_until', help='and on or before this date (default: no upper bound)')
    parser.add_argument('--exclude', nargs='*', default=[], help='CSVs with an nct_id column to leave out of the '
                                                                 'fresh set')
    parser.add_argument('--min_start', default='2014-01-01', help='earliest start date in the fresh set')
    parser.add_argument('--records_path', help='JSONL to write the fresh set\'s records to, results removed')
    parser.add_argument('--save_path', required=True)
    args = parser.parse_args(argv)
    if bool(args.trials) == bool(args.results_posted_after):
        parser.error('give exactly one of --trials and --results_posted_after')

    if args.trials:
        ids = pd.read_csv(args.trials)['nct_id'].drop_duplicates().tolist()
        df, failed = label_trials(ids, args.cache_dir)
        if failed and not args.allow_fetch_failures:
            sys.exit(f'{len(failed)} trials could not be fetched (first: {", ".join(failed[:5])}); nothing written. '
                     'Rerun to retry them, or pass --allow_fetch_failures.')
        print(f'{df.label.mean():.3f} of the labeled trials have p < {ALPHA}')
    else:
        exclude = set()
        for path in args.exclude:
            exclude |= set(pd.read_csv(path)['nct_id'])
        studies = search_studies(fresh_query(args.results_posted_after, args.results_posted_until))
        df, records = fresh_set(studies, exclude, args.min_start)
        if args.records_path:
            with open(args.records_path, 'w') as f:
                for r in records:
                    f.write(json.dumps(r) + '\n')
        print(f'{len(studies)} trials found, {len(df)} kept with a primary p-value: '
              f'{df.phase.value_counts().to_dict()}')
    df.to_csv(args.save_path, index=False)


if __name__ == '__main__':
    main()
