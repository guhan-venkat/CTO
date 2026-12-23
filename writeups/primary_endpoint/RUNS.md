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

## predictions/refits.csv, predictions/snapshot_dates.csv

`refits.py --refits 40` (the ROC-AUC of each refit; the per-trial predictions are not kept), and `snapshot_records.py` on
the CTTI snapshot (`CTTI.zip` in CTO's released data) with the current records above.

## predictions/spot.csv.gz

`train_spot.py` with seeds 0, 1 and 2, on the same training files as HINT (arms `top` and `endpoint`), with PyTrial's
main branch and PyTorch 2.3.1 on a GPU. All trials were embedded with Trial2Vec's released model from their registry
record, because the released table stops in 2022.

## predictions/trial_facts.csv.gz

`trial_facts.py`, run on 2026-12-22. Every label in the fresh and development lists was the same that day.

## Tables

`make_results.py` recomputes every table from these files and the trial lists, and writes `figdata/results.json`;
`make_figs.py` draws the figures from `figdata/`.
