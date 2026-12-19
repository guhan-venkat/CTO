# Training trial-outcome models on primary-endpoint results

The write-up behind `primary_endpoint/`.

| File | What |
| --- | --- |
| `endpoint_note.tex`, `endpoint_note.pdf` | The note. Commit 9b2189a has the version sent on 23 November; `git diff 9b2189a -- writeups/` shows what the review changed. |
| `figs/` | Its figures. |
| `predictions/` | The predictions behind every table: `registry.csv.gz` (one column per registry-model run), `hint.csv.gz` and `biobert.csv.gz` (one row per seed), `fold_seeds.csv.gz` (the fold fix). `RUNS.md` has the command for each. |
| `make_results.py` | Recomputes every table from `predictions/` and `primary_endpoint/trials/`, and writes `figdata/results.json`. |
| `make_figs.py` | Draws `figs/` from `figdata/`. `label_agreement.json` and `anatomy.json` come from the October analysis of TOP's training data described in the note. |

```bash
python writeups/primary_endpoint/make_results.py
python writeups/primary_endpoint/make_figs.py
cd writeups/primary_endpoint && tectonic endpoint_note.tex    # or pdflatex
```
