# How each prediction file was made

All runs were made on one Linux machine (scikit-learn 1.9.1, pandas 3.1.0, numpy 2.4.6; HINT and BioBERT with PyTorch
2.11 on CPU), from the code in this branch, with the inputs described in `primary_endpoint/README.md`. Records were
passed in this order (a trial in several files keeps its first record): TOP trials, earlier CTO trials, post-2014 CTO
trials, extra records for CTO's human-labeled trials, trials still running in October 2024, an earlier fresh set, and
the fresh set (results removed).

The last seven rows of the `registry.csv.gz` table, the refits and SPOT were run later on a second machine with the same scikit-learn,
pandas and numpy versions. The main columns were run again there first and came out identical.

Common arguments below are `$IN`:

```bash
IN="--hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ --cto_path cto/ --records <the files above>"
SCORE="--score primary_endpoint/trials/endpoint_fresh.csv primary_endpoint/trials/endpoint_dev.csv primary_endpoint/trials/human_labeled.csv"
EP="--endpoint_labels primary_endpoint/trials/endpoint_train.csv"
```

## predictions/registry.csv.gz

One row per scored trial and phase; each run's columns get the suffix shown.

| Columns | Command |
| --- | --- |
| `top_label`, `endpoint_label`, `cto_label` | `registry_model.py $IN $EP $SCORE --arms top_label endpoint_label cto_label` |
| `*_old` | `registry_model.py $IN $SCORE --endpoint_labels <endpoint_train.csv as committed before this review, 5,112 trials>` |
| `*_same1758` | `registry_model.py $IN $EP $SCORE --train_on top_with_endpoint --arms top_label endpoint_label cto_label` |
| `*_same5801` | `registry_model.py $IN $EP $SCORE --train_on endpoint_trials --arms top_label endpoint_label cto_label` |
| `endpoint_label_superiority` | `registry_model.py $IN $EP $SCORE --endpoint_column label_superiority --arms endpoint_label` |
| `endpoint_label_first` | `registry_model.py $IN $EP $SCORE --endpoint_column label_first --arms endpoint_label` |
| `*_sanitize_all` | `registry_model.py $IN $EP $SCORE --sanitize_all_text` |
| `*_no_outcomes` | `registry_model.py $IN $EP $SCORE --no_outcome_fields` |
| `top_label_no_pool` | `registry_model.py $IN $EP $SCORE --no_pool --arms top_label` |
| `top_label_no_pvotes` | `registry_model.py $IN $EP $SCORE --drop_votes pvalues --arms top_label` |
| `*_no_pvotes_same5801`, `endpoint_on_*_same5801` | `registry_model.py $IN $EP $SCORE --train_on endpoint_trials --drop_votes pvalues --arms top_label endpoint_on_top endpoint_on_pool endpoint_label` |
| `*_completed` | the runs of `top_label` and `top_label_no_pvotes` with `--train_ids <the trials whose status is COMPLETED in CTTI's studies.txt>` |
| `endpoint_label_hint3414` | `registry_model.py $IN $EP $SCORE --train_ids <the hint3414 rows of training_ids.csv> --arms endpoint_label` |
| `endpoint_label_hint_inputs` | the same with `--hint_inputs_only` |
| `*_oct2024` (fresh trials only) | the runs of `top_label` and `cto_label`, and of `*_no_pvotes_same5801`, with `snapshot_records.py`'s output first in `--records` and only `endpoint_fresh.csv` in `--score` |

## predictions/fold_seeds.csv.gz

The fold fix on the lists as committed before this review (924 fresh and 3,271 dev trials, with their labels): the
code at 9795f92 (row folds) and the same code with only the folds grouped by trial, each with fold seeds 0 to 4 (the
`seed` argument of `_channel_scores`) and everything else unchanged.

## predictions/hint.csv.gz

`hint_inputs.py train` and `hint_inputs.py score` (fresh, dev and human-labeled lists) as in the README, the criteria
embeddings of the earlier runs plus `criteria_embeddings.py`'s recipe for every sentence they lacked, then
`train_hint.py` with seeds 0, 1 and 2, once with `--train 'hint_endpoint/phase_{phase}_train.csv'` (arm `endpoint`) and
once with `--train 'data/phase_{phase}_train.csv'` (arm `top`), `--threads 2`.

## predictions/biobert.csv.gz

`endpoint_baselines.py embed` on the fresh and dev lists, then `endpoint_baselines.py train` with seeds 0, 1 and 2.

## predictions/snapshot_dates.csv

`snapshot_records.py` on the CTTI snapshot (`CTTI.zip` in CTO's released data) with the current records above.

## predictions/refits.csv, predictions/learners.csv.gz

`refits.py $IN --snapshot_records snapshot_fresh.jsonl --refits 40` (the ROC-AUC of each refit; the per-trial predictions
are not kept) and `learners.py $IN --snapshot_records snapshot_fresh.jsonl`. The refits on TOP's own trials and CTO's
label, those scored on the October 2024 records and the human-labeled trials, and the other learning algorithms were added
last, on a third machine with the same versions; the refits made before were run again there and came out identical.

The pooled, later and HINT-input columns and the subset refits were run after that with a scratch script. `learners.py`
and `refits.py` were then run for them on the same kind of machine and gave the same scores (`endpoint_later` differs in
the order of its training rows, and the file holds the scores of `learners.py`). For the later columns the records must
include the CTO trials that started in 2014 or later.

The columns that change only the weight or only the label of the endpoint trials (`pooled_same_weight`, `extended_top_w1`,
`extended_top_w5`, `extended_top_no_p_w1`) and the `bootpool` refits came last and were run with `learners.py` and
`refits.py` themselves.

The columns for CTO's probability and its cut at 0.75 (`cto_prob`, `cto_075`, their `_same5801` versions, `cto_posted`,
`cto_prob_posted` and `cto_prob_later_same`) and the `bootcto` refits were run on 22 December, once we saw that
CTO's probability already records the significant p-values. Until then only the 0/1 label had been compared. `cto` was
run again with them and gave the same scores as before.

On 23 December came the `bootmain` refits (numbers 40 to 199 of the endpoint trials, extended TOP, TOP
and CTO's probability, so that the comparisons with the three benchmarks rest on 200 refits) and the columns
`cto_prob_light`, `cto_prob_posted_light`, `cto_prob_later` and `extended_top_flat`. The last runs, the same day, were the
`bootposted` refits (numbers 40 to 149 of `pooled` and `cto_prob_posted`), because the first set had shown more spread on
the test set than the 40 refits before it. The plan had been to go to 199 here too. The number was cut before the first of
them started, to stay within the compute budget.

The refit intervals on the randomized superiority trials, the pairs matched on phase and sponsor class, the comparison
of the registry model's gain with that of the published models, and the scores on all 2,672 completed human-labeled
trials were added on 23 December. They use predictions that existed already.

The last columns, on the same day and machine type, are the two relabeled sets for the other algorithms (tasks
`learners` and `text` with `pooled` and `cto_prob_posted`; the registry model's own scores for these sets were run again
in the same jobs and came out identical), CTO's completed trials (`cto_prob_completed`, `cto_075_completed`), CTO's label
as its notebook builds it (`cto_notebook`), and extended TOP with the endpoint label only for the trials outside TOP
(`pooled_outside`).

## predictions/spot.csv.gz

`train_spot.py` with seeds 0, 1 and 2, on the same training files as HINT (arms `top` and `endpoint`), with PyTrial's
main branch and PyTorch 2.3.1 on a GPU. All trials were embedded with Trial2Vec's released model from their registry
record, because the released table stops in 2022.

## predictions/trial_facts.csv.gz

`trial_facts.py`, run on 2026-12-22. Every label in the fresh and development lists was the same that day.

## Tables

`make_results.py` recomputes every number from these files and the trial lists, and writes `figdata/results.json`.
`make_tables.py` writes `tables/` and `make_figs.py` draws `figs/` from `figdata/`. `benchmark_labels.py $IN` writes
`figdata/benchmark_labels.json`: how the benchmark labels agree with the posted results, and the size of each training set.
`characteristics.py $IN` writes `figdata/characteristics.json`, the table of what the trials in each set look like.
