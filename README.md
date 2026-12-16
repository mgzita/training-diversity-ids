# Training-environment diversity in unsupervised intrusion detection

Code and per-seed results for "Training-Environment Diversity in Unsupervised
Intrusion Detection: A Controlled Cross-Domain Evaluation" (AE, DAE, Deep SVDD;
CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15, BoT-IoT).

Datasets are not included. Download them from their original providers.

## Layout

- `preprocessing/`: pooled preprocessing (`run_preprocessing_v2.py`, `config.py`)
  and the global deduplication and 70/10/20 split (`build_clean_splits.py`).
- `scripts/build_split_702010.py`: the disjoint 70/10/20 split.
- `scripts/rescale_foldwise.py`: source-only preprocessing. Rebuilds the arrays
  from raw flows, checks that the original training and validation arrays are
  reproduced exactly, re-selects features when CIC-IDS2017 is not a source, fits
  the IQR scaler on the source environments only, and writes `manifest.json`,
  `scaler_report.csv` and `ambiguity_report.json`.
- `scripts/common.py`, `scripts/run_experiments.py`: models and experiments.
  Set `V3_ROOT` to the scaler-set folder, then run
  `python run_experiments.py <ae|dae|svdd> <single|matched2|singleunsw|lodo-cic17|lodo-cic18|lodo-unsw>`.
- `scripts/run_baselines.py`, `scripts/run_distances.py`: classical baselines and
  the MMD and Sliced Wasserstein distances.
- `results/source_only/`: five-seed results under source-only preprocessing.
- `results/pooled/`: five-seed results under pooled preprocessing (Multi-Matched,
  Multi-Full, and the first run of the Single, Two-env, UNSW-only and LODO
  conditions, kept for comparison).

## Preprocessing sets

| Set | Fitted on | Features | Used for |
|---|---|---|---|
| src_cic17 | CIC17 | 18 | Single |
| src_cic17_cic18 | CIC17, CIC18 | 18 | Two-env matched, LODO (UNSW held out) |
| src_cic17_unsw | CIC17, UNSW | 18 | LODO (CIC18 held out) |
| src_cic18_unsw | CIC18, UNSW | 22 | LODO (CIC17 held out) |
| src_unsw | UNSW | 19 | UNSW-only |

Seeds: 42, 123, 456, 789, 999.
