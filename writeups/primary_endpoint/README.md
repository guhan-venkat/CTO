# Training trial-outcome models on primary-endpoint results

The write-up behind `primary_endpoint/`.

| File | What |
| --- | --- |
| `paper.tex`, `refs.bib`, `paper.pdf` | The paper draft. |
| `figs/` | Its figures. |
| `note/` | The technical note the paper replaces, as it stood after the review. Commit 9b2189a has the version sent on 23 November. |
| `predictions/` | The predictions behind every table: `registry.csv.gz` (one column per registry-model run), `hint.csv.gz` and `biobert.csv.gz` (one row per seed), `fold_seeds.csv.gz` (the fold fix). `RUNS.md` has the command for each. |
| `trial_facts.py` | Reads status, sponsor, allocation and analysis type of the fresh and development trials from ClinicalTrials.gov into `predictions/trial_facts.csv.gz`, for the checks in the paper. Only needed to refresh that file. |
| `make_results.py` | Recomputes every table from `predictions/` and `primary_endpoint/trials/`, and writes `figdata/results.json`. |
| `make_figs.py` | Draws `figs/` from `figdata/`. `label_agreement.json` and `anatomy.json` come from the October analysis of TOP's training data. |

```bash
python writeups/primary_endpoint/make_results.py
python writeups/primary_endpoint/make_figs.py
cd writeups/primary_endpoint && tectonic paper.tex    # or latexmk -pdf paper.tex
```

## What changed from the note and the review reply

- Where the gain over TOP's label comes from. The note split it over all pairs of trials, and the two test sets disagreed:
  about a third from the training trials on the fresh set and two thirds on the development set. Part of that gain is
  learning that Phase III trials meet their endpoint more often. Counting only pairs from the same phase, the sets
  agree at about four fifths (`share_from_trials` in `figdata/results.json`; the interval on the fresh set is wide). The
  soft label used in that step reads CTO's p-value vote, so the paper does not claim that the label adds little.
- The p-value rule. The review reply on PR #3 suggested replacing the smallest p-value with the first analysis. On the
  development set the model trained on the first analysis does slightly worse on the main label (0.717 against 0.724),
  so the paper keeps the smallest p-value as the main rule and reports both.
- New checks. Stricter labels, completed trials only, sponsors resampled as a whole, the trials each model scores lowest,
  a ranking by phase alone, and the registry model on half as many training trials as HINT.
- Prior work. The first version of HINT (arXiv 2102.04252v3) also labeled trials by the primary p-value. The paper
  cites it.
