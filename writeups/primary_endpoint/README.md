# Training trial-outcome models on primary-endpoint results

The write-up behind `primary_endpoint/`.

| File | What |
| --- | --- |
| `paper.tex`, `refs.bib`, `paper.pdf` | The paper draft. |
| `figs/` | Its figures. |
| `note/` | The technical note the paper replaces, as it stood after the review. Commit 9b2189a has the version sent on 23 November. |
| `predictions/` | The predictions behind every table: `registry.csv.gz` (one column per registry-model run), `hint.csv.gz`, `biobert.csv.gz` and `spot.csv.gz` (one row per seed), `fold_seeds.csv.gz` (the fold fix). `RUNS.md` has the command for each. |
| `label_check/` | The 100 trials whose label was checked against published results: what was read, from which source, and how it was decided. |
| `refits.py` | Refits the registry model on resampled, random and smaller sets of training trials (`predictions/refits.csv`). |
| `snapshot_records.py` | Rebuilds the fresh trials' records from the October 2024 snapshot, to score them without anything edited later. |
| `trial_facts.py` | Reads status, sponsor, allocation and analysis type of the fresh and development trials from ClinicalTrials.gov into `predictions/trial_facts.csv.gz`, for the checks in the paper. Only needed to refresh that file. |
| `make_results.py` | Recomputes every table from `predictions/` and `primary_endpoint/trials/`, and writes `figdata/results.json`. |
| `make_figs.py` | Draws `figs/` from `figdata/`. `label_agreement.json` and `anatomy.json` come from the October analysis of TOP's training data. |

```bash
python writeups/primary_endpoint/make_results.py
python writeups/primary_endpoint/make_figs.py
cd writeups/primary_endpoint && tectonic paper.tex    # or latexmk -pdf paper.tex
```
