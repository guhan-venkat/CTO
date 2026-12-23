# Training trial-outcome models on primary-endpoint results

The write-up behind `primary_endpoint/`.

| File | What |
| --- | --- |
| `paper.tex`, `refs.bib`, `paper.pdf` | The paper draft. |
| `figs/`, `tables/` | Its figures and tables. |
| `note/` | The technical note the paper replaces, as it stood after the review. Commit 9b2189a has the version sent on 23 November. |
| `predictions/` | The predictions behind every table: `registry.csv.gz` (one column per registry-model run), `learners.csv.gz` (one column per training set for each model in `learners.py`), `hint.csv.gz`, `biobert.csv.gz` and `spot.csv.gz` (one row per seed), `fold_seeds.csv.gz` (the fold fix). `RUNS.md` has the command for each. |
| `label_check/` | The 220 trials whose label was checked against published results: what was read, from which source, and how it was decided. |
| `learners.py` | Logistic regression, a random forest and a text-only model on every training set and both relabeled sets, and the registry model on fewer inputs, on benchmark labels pooled with posted results at several weights, on other versions of CTO's label, and on later trials (`predictions/learners.csv.gz`). |
| `refits.py` | Refits the registry model on resampled, random and smaller sets of training trials (`predictions/refits.csv`). |
| `snapshot_records.py` | Rebuilds the fresh trials' records from the October 2024 snapshot, to score them without anything edited later. |
| `trial_facts.py` | Reads status, sponsor, allocation and analysis type of the fresh and development trials from ClinicalTrials.gov into `predictions/trial_facts.csv.gz`, for the checks in the paper. Only needed to refresh that file. |
| `benchmark_labels.py` | Agreement of the benchmark labels with the posted results, and the size of each training set (`figdata/benchmark_labels.json`). |
| `characteristics.py` | Phase, start year, design, sponsor and condition of the trials in each training and test set (`figdata/characteristics.json`). |
| `make_results.py` | Recomputes every number from `predictions/` and `primary_endpoint/trials/`, and writes `figdata/results.json`. |
| `make_tables.py` | Writes `tables/` from `figdata/`. |
| `make_figs.py` | Draws `figs/` from `figdata/`. `label_agreement.json` and `anatomy.json` come from the October analysis of TOP's training data. |

The paper says *posted-result label* and *posted-result trials* where the code says endpoint label and endpoint trials, and
*extended TOP* where the code says `top_label`. `top_label_no_pool` is TOP's own trials. CTO's label comes in three versions:
`cto_prob` is its probability of success as a soft label, `cto_075` the probability above 0.75, and `cto`, or `cto_label`
in the older files, the probability above 0.5. `cto_notebook` is the label that CTO's notebook trains on, which counts
every completed trial with a posted p-value as a success and cuts the probability at 0.75 for the rest. The `_w1` and
`_x5` endings mean that the 5,801 trials have a weight of 1 or 5 inside extended TOP, `_flat` that every trial has a
weight of 1, `_light` that CTO's trials outside the 5,801 have a weight of 0.25, and `_completed` that only CTO's
completed trials are kept. The paper's *relabeled* sets, in which the 5,801 trials carry their posted results at full
weight, are `pooled` (extended TOP) and `cto_prob_posted` (CTO). In `pooled_outside` only the trials outside TOP do.

```bash
python writeups/primary_endpoint/make_results.py
python writeups/primary_endpoint/make_tables.py
python writeups/primary_endpoint/make_figs.py
cd writeups/primary_endpoint && tectonic paper.tex    # or latexmk -pdf paper.tex
```
