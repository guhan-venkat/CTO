# Primary-endpoint labels

This module labels trials by whether they met their primary endpoint, using the results they posted on
ClinicalTrials.gov, and trains outcome models on that label. It has the code for the label, the scripts that build the
trial lists, the lists themselves, a registry model trained on TOP's label, on the endpoint label or on CTO's label,
HINT, SPOT and CTO's BioBERT baseline trained on TOP's label or on the endpoint label, and the evaluation.

## The label

For each trial with posted results, take the first outcome listed as PRIMARY in the ClinicalTrials.gov v2 API
(`resultsSection.outcomeMeasuresModule`) that reports at least one analysis with a usable p-value. The label is 1 if
the smallest p-value among that outcome's analyses is below 0.05 and 0 otherwise. Trials that report no primary
p-value, which includes many single-arm trials, get no label.

How p-value strings are read (`parse_p_value`): `<0.001` and `≤0.001` are read as just under 0.001 (floored at 0, so
`<0.000` is 0). `>0.05` and `≥0.05` are lower bounds: at or above 0.05 they still say the test was not significant and
are read as that bound, while a bound under 0.05 (`>0.01`) cannot decide the label and is skipped. A decimal comma
(`0,03`) or a space after the point (`0. 98`) is read as a decimal point, and anything outside [0, 1] (`-1.75`, `1.9`) is
skipped. Skipping every `>` value instead would move the decision to a later primary outcome for trials whose first
outcome reports only `>0.05`.

The label does not look at the direction of the effect or at which outcome the sponsor meant as primary when several
are listed. Two variants are written next to it, and `n_analyses` counts the analyses with a p-value on the outcome that
decides the label:

- `label_superiority`: the same rule on superiority analyses only (`nonInferiorityType` SUPERIORITY, or the combined
  SUPERIORITY_OR_OTHER category that results entered before 2017 use), so non-inferiority and equivalence tests never
  decide it.
- `label_first`: the first analysis with a p-value instead of the smallest.

### Checks of the label

Coverage: the share of trials with posted results (in the CTTI snapshot) that get a label.

| Trials with posted results | Phase I | Phase II | Phase III | All |
| --- | --- | --- | --- | --- |
| Training universe (21,061) | 10.5% | 22.0% | 45.0% | 27.5% |
| Development universe (12,859) | 9.4% | 26.2% | 41.9% | 25.4% |
| CTO's human-labeled trials (3,327) | 18.6% | 46.7% | 68.7% | 52.3% |

Of the 9,588 unlabeled development trials, 8,527 report no statistical analysis on any primary outcome and 1,061
report analyses without a usable p-value.

The variants, on each list (agreement with `label` where the variant gives one):

| List | Trials | Share labeled 1 | Superiority variant: covers / agrees | First analysis: agrees | One analysis / four or more |
| --- | --- | --- | --- | --- | --- |
| `endpoint_train.csv` | 5,801 | 0.601 | 88.7% / 99.6% | 94.7% | 65.7% / 8.5% |
| `endpoint_dev.csv` | 3,271 | 0.541 | 75.7% / 99.8% | 95.4% | 66.0% / 9.2% |
| `endpoint_fresh.csv` | 922 | 0.565 | 80.9% / 99.9% | 96.9% | 73.0% / 5.0% |

More analyses do come with more 1s (training list: 0.53 with one analysis, 0.69 with two, 0.75 with three, 0.80 with
four or more), which is what taking the minimum over analyses would do, although trials with several arms also differ
in other ways. Models trained and scored on each variant are compared in the write-up.

Agreement with CTO's human labels (`human_labeled.csv`, the 1,739 of CTO's human-labeled trials that have an endpoint
label): 59.3%, Cohen's kappa 0.15. On these trials the human label equals the registry status: all 1,475 that completed
are labeled 1 and all 264 that stopped early are labeled 0 (CTO's released label matches it on all 1,739). So it does not
check the endpoint label where the two could differ, on completed trials: the endpoint label is 0 for 631 of the 1,475
(Phase I 27 of 55, Phase II 373 of 674, Phase III 231 of 746). Of the 264 stopped trials, 187 have endpoint label 0.

## Trial lists

`trials/` has the lists, built by `build_trial_lists.py` (commands in its docstring). Results for the training and
development lists were fetched from ClinicalTrials.gov in October 2026 (691 training trials on 2026-12-18, see below);
the fresh query was run on 2026-10-30 and again on 2026-12-18.

| File | Trials | What |
| --- | --- | --- |
| `endpoint_train.csv` | 5,801 | Training trials: TOP's training and validation trials, plus CTO trials outside TOP that started before 2014, that have posted results in the CTTI snapshot and report a primary p-value. Columns `nct_id`, `results_first_submitted` and the label columns. |
| `endpoint_dev.csv` | 3,271 | Development set: CTO trials outside TOP that started in 2014 or later, had posted results by the CTTI snapshot, and report a primary p-value, except the trials of an earlier fresh set (set F26 in `held_out_earlier.csv`). |
| `endpoint_fresh.csv` | 922 | Fresh set: Phase 1, 2 or 3 interventional drug or biologic trials whose results were first posted from 2024-10-03 (after the CTTI snapshot's last results date) to 2026-10-30, that started in 2014 or later, have a single phase and report a primary p-value. Every TOP trial, training-pool trial, development trial, CTO human-labeled trial and every trial in `held_out_earlier.csv` is left out. |
| `human_labeled.csv` | 7,445 | CTO's human-labeled trials no model here trains on (not in TOP, started in 2014 or later), with a single phase I-III and a registry record: `human_label`, `completed`, and the endpoint label where the trial has one. |
| `held_out_earlier.csv` | 17,013 | Trials held out in earlier experiments (sets F26, P1720 and DEV2), left out of the dev and fresh sets as above. |

The dev, fresh and human-labeled lists have `phase` (I, II or III), `start`, `cto_label` (CTO's released label for that
trial and phase, where CTO has one: all dev and human-labeled trials, 28% of fresh trials) and `hint_readable` (1 if
`hint_inputs.py` can build the trial's HINT row, that is, it has a drug SMILES string from PubChem and an ICD code).

Rebuilding from the cached results gives the committed dev list exactly, and the fresh query returns the same 6,211
trials it did on 2026-10-30 and the same labels. The training list used in the 11/23 PDF had 5,112 trials: the script
that built it treated 691 trials whose results request kept failing as trials without a p-value. `build_trial_lists.py`
stops instead, and the list now has all 5,801.

The snapshot has results submitted up to 2 October 2024 and posted up to 24 October. The results of 6 training trials and
12 fresh trials were posted between 3 and 24 October; all other training results came before and all other fresh results
after. TOP's test trials are not used for training or evaluation; `disease_to_icd` and the criteria-embedding
globs read TOP's test files for their disease and ICD pairs and their criteria sentences only.

## Running

Commands run from the repository root, as for the other modules. Inputs:

- `--hint_path`: the `data/` folder of the [TOP repository](https://github.com/futianfan/clinical-trial-outcome-prediction).
- `--data_path`: the CTTI (AACT) tables, as for `labeling/lfs.py`. Only `studies.txt` is read.
- `--cto_path`: a folder with the released `phase1_CTO_rf.csv`, `phase2_CTO_rf.csv` and `phase3_CTO_rf.csv` from
  [Hugging Face](https://huggingface.co/datasets/chufangao/CTO). Their votes give the earlier CTO trials a soft TOP
  label, and their `pred_proba` is CTO's label.
- `--records`: ClinicalTrials.gov v2 records, one JSON study per line. `--fetch_records` downloads any training or
  scored trial missing from the first file (about 55,000 trials the first time), without the results section; a request
  that keeps failing stops the run, and IDs ClinicalTrials.gov has no record for are printed.

Network failures are never recorded as data: a results or record request that keeps failing stops the script (rerun to
continue from the cache), and a PubChem lookup is cached only when PubChem answers (a SMILES string, or no such compound).

### Registry model

```bash
python primary_endpoint/registry_model.py --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \
    --cto_path cto/ --records records.jsonl --fetch_records \
    --endpoint_labels primary_endpoint/trials/endpoint_train.csv \
    --score primary_endpoint/trials/endpoint_fresh.csv primary_endpoint/trials/endpoint_dev.csv \
    --arms top_label endpoint_label cto_label --save_path registry_predictions.csv --n_jobs 8
```

Features come from each trial's registration only (`registry_features.py`): 78 numeric fields from the design, arms,
interventions, outcome counts and time frames, eligibility, sponsor and oversight, with no enrollment, status,
completion dates or results; and one score per free-text field (eligibility criteria, titles, primary and secondary
outcomes, summary, conditions, interventions, arm descriptions), each from a TF-IDF logistic regression fit
out-of-fold on the training rows, with every row of a trial in the same fold. For TOP trials, two more text fields hold
TOP's own inputs (criteria, and drug, disease and ICD strings); for other trials they hold the registry equivalents.

Records are the current version, so sentences with words like "terminated" or "enrollment was closed" are dropped from
the summary, descriptions, outcomes and keywords first. The eligibility criteria and the titles are not filtered, and
the outcome counts and time frames are also current-version fields that sponsors can edit when they post results.
`--sanitize_all_text` filters every text field and `--no_outcome_fields` drops the outcome text, counts and time frame;
the write-up reports both.

Gradient-boosted trees (5 seeds averaged) take both. The output has one column per arm (`--arms`):

- `top_label`: TOP's training and validation trials with TOP's label, plus the earlier CTO trials outside TOP with a
  soft label at weight 0.25. The soft label maps a trial's CTO votes (status, p-values, results reported, adverse
  events, sites and so on) to TOP's label and is fit on TOP's training and validation trials. Votes that describe
  later trials or the market (linkage, stock price, news, more recent update) are not used.
- `endpoint_label`: the same features and code, fit on the trials in `endpoint_train.csv`. `--endpoint_column
  label_superiority` or `label_first` trains on a variant.
- `cto_label`: the rows of `top_label` with CTO's released label (`pred_proba` above 0.5) and weight 1.

`--train_on top_with_endpoint` or `endpoint_trials` trains every arm on the same trials, one row per trial and weight
1, so only the label differs: the 1,758 TOP training and validation trials that have an endpoint label, or all
5,801 (TOP's label for TOP trials, the soft label for the others). With `endpoint_trials` two more arms switch the label of
one group at a time: `endpoint_on_top` uses the endpoint label for TOP's trials only, `endpoint_on_pool` for the others
only. A scored trial must have a record and must not be a training trial; `predict` stops otherwise.

Four options help show where a gain comes from. `--no_pool` trains on TOP's own trials without
the soft-labeled ones. `--drop_votes pvalues` refits the soft label without CTO's p-value vote, which carries part of the
endpoint result. `--train_ids FILE` trains only on the trials in a CSV, for example the ones HINT can read, and
`--hint_inputs_only` keeps only the fields HINT is given (phase, criteria, drugs and diseases).

On one machine every run gives the same predictions. Between machines they shift slightly, because small
floating-point differences change some tree splits.

### HINT on the endpoint label

```bash
# HINT's input files: endpoint-labeled training trials, and the trials to score
python primary_endpoint/hint_inputs.py train --hint_path clinical-trial-outcome-prediction/data/ --data_path CTTI/ \
    --cto_path cto/ --records records.jsonl --endpoint_labels primary_endpoint/trials/endpoint_train.csv \
    --save_dir hint_endpoint/
python primary_endpoint/hint_inputs.py score --hint_path clinical-trial-outcome-prediction/data/ \
    --records records.jsonl --trials primary_endpoint/trials/endpoint_fresh.csv --name fresh --save_dir hint_endpoint/

# HINT's criteria embeddings (the released data/sentence2embedding.pkl is empty); a GPU helps
python primary_endpoint/criteria_embeddings.py --hint_repo clinical-trial-outcome-prediction \
    --files 'clinical-trial-outcome-prediction/data/phase_*_*.csv' 'hint_endpoint/*.csv' \
    --save_path sentence2embedding.pkl

# retrain HINT from scratch, once per seed, on the endpoint label and on TOP's label
cd clinical-trial-outcome-prediction
for seed in 0 1 2; do
  python ../primary_endpoint/train_hint.py --train '../hint_endpoint/phase_{phase}_train.csv' \
      --score '../hint_endpoint/fresh_phase_{phase}.csv' --embeddings ../sentence2embedding.pkl \
      --seed $seed --save_path ../hint_preds/endpoint_s$seed.csv
  python ../primary_endpoint/train_hint.py --train 'data/phase_{phase}_train.csv' \
      --score '../hint_endpoint/fresh_phase_{phase}.csv' --embeddings ../sentence2embedding.pkl \
      --seed $seed --save_path ../hint_preds/top_s$seed.csv
done
```

`hint_inputs.py` keeps TOP's own rows for TOP trials and builds the others from their records: drug SMILES strings
from PubChem (cached in `pubchem_smiles.json`), ICD codes by exact disease-name match against the pairs in TOP's
files, and the eligibility text. `train_hint.py` uses the per-phase settings of the TOP repository's
`learn_phase*.py` (at commit 8dc0497), seeds `random`, `numpy` and `torch`, and runs on CPU. Predictions vary between
seeds and machines, so average at least three seeds and compare HINT runs made on the same machine.

### SPOT

`train_spot.py` trains PyTrial's SPOT on the same files as HINT, with the settings of `baselines/run_spot.py`. PyTrial
embeds the criteria itself. SPOT also needs a Trial2Vec vector for every trial, and the released table stops in 2022, so
newer trials have to be embedded with Trial2Vec's released model. The script takes the vectors as an `.npz` file.

```bash
for s in 0 1 2; do
  python primary_endpoint/train_spot.py --pytrial PyTrial/ --train 'hint_endpoint/phase_*_train.csv' \
      --score 'hint_endpoint/fresh_phase_*.csv' 'hint_endpoint/dev_phase_*.csv' --fields fields.csv \
      --trial2vec trial2vec.npz --seed $s --save_path spot_endpoint_s$s.csv
done
```

### BioBERT baseline

`endpoint_baselines.py` runs CTO's BioBERT baseline (`baselines/biobert_trial_outcome.py`: its text, embedding, MLP
and training loop) once on TOP's label and once on the endpoint label; its docstring has the commands. Every trial gets
a text, so it scores all trials, not only the HINT-readable ones.

### Evaluation

```bash
python primary_endpoint/evaluate_endpoint.py --labels primary_endpoint/trials/endpoint_fresh.csv \
    --predictions registry_predictions.csv \
    --hint hint_endpoint='hint_preds/endpoint_s*.csv' hint_top='hint_preds/top_s*.csv' \
    --compare top_label:endpoint_label hint_endpoint:endpoint_label hint_top:endpoint_label
```

Each `a:b` pair reports ROC-AUC of both models and AUC(b) - AUC(a) with a 95% interval from 2,000 paired bootstrap
resamples of trials, on the trials both models scored. The `all` row uses every (failure, success) pair. The `within`
row uses only pairs from the same phase: Phase III trials meet their endpoint more often than Phase II trials, so a model
can gain on `all` by learning which phase does better, and `within` shows whether it separates trials of the same phase.
The other rows are the phases with at least 30 trials and both classes. `--label_column` scores against another column:
`cto_label`, a variant such as `label_superiority`, or `human_label` in `human_labeled.csv`. `--hint` takes `name=glob`
pairs of per-seed files (`train_hint.py`, `endpoint_baselines.py`) and averages the seeds.

Two sizes to keep in mind: the fresh set has 32 Phase I trials, so its Phase I row barely clears the 30-trial minimum
and its interval is very wide; and HINT reads only the HINT-readable trials (a minority of the fresh set), so every
comparison with HINT is on that subset.

## Tests

```bash
pytest primary_endpoint
```

The tests run offline on small synthetic records. The HINT tests use a stub of HINT's package and a tiny randomly
initialized BERT, and need torch and transformers.
