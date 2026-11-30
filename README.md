# MSKT-DF: Difficulty- and Forgetting-aware Multi-Scale Knowledge Tracing

Code and experiment notebooks for **MSKT-DF**, an extension of MSKT (Zhou et al., *Scientific Reports*, 2025) for knowledge tracing, built on [pykt-toolkit](https://github.com/pykt-team/pykt-toolkit).

MSKT-DF adds three components to MSKT, each switchable for ablation:

1. **Difficulty-aware embeddings** (`use_rasch`): concept embedding plus a scalar question difficulty times a concept variation vector (Rasch-style).
2. **Forgetting-aware sparse attention** (`use_forget`): a learned per-head decay on every attention score, `-softplus(theta) * log(1 + gap)`, with the gap in minutes when timestamps exist, otherwise in steps.
3. **Gated knowledge-state fusion** (`use_gate`): `ks = g * dec + (1 - g) * (dec * enc)` instead of a fixed product.

## Repository layout

| Path | What it is |
|---|---|
| `mskt_df/mskt_df_model.py` | The MSKT-DF model (pykt-compatible). |
| `mskt_df/mskt-df.ipynb` | Main MSKT-DF experiment on ASSIST2009, 2012, 2015 and 2017. |
| `mskt_df_ablation/`, `mskt_df_l2/` | Ablation study and L2 regularisation sweep. |
| `mskt_baselines/` | SAKT, SAINT and MSKT baselines. |
| `mskt_assist2009/`, `assist2012/`, `assist2015/` | Earlier MSKT runs per dataset. |
| `audit/`, `repro/`, `padding/`, `tune/` | Leakage audit, reproduction of the original MSKT paper, padding diagnostic, hyperparameter tuning. |
| `review_*/` | Review-round experiments: AKT and simpleKT baselines, MSKT-DF tuning, 3-seed padding runs, ASSIST2012 runs. |
| `review_analysis/` | `build.py` (generates the `review_*` notebooks from `mskt_df`), `significance.py` (per-student Wilcoxon tests and paired bootstrap), and the final tables in `results/`. |
| `mskt_dfplus/` | Side experiment adding AKT-style features (retriever, MLP head) to MSKT-DF. It did not beat AKT; see `RESULTS_DFPLUS.md`. |
| `results/` | Result tables (CSV/JSON) for every run. `RESULTS_SUMMARY_all_datasets.csv` is the overview. |

Each experiment folder holds a Kaggle notebook and its `kernel-metadata.json`. Logs, per-student prediction files and model checkpoints are not included.

## Protocol

- pykt student-level split: 20% of students for test, 5-fold CV with fold 0 used for validation.
- Max sequence length 200, early stopping on validation AUC, decision threshold 0.5.
- Seeds 42, 3407 and 2024; results are reported as mean ± sample standard deviation.
- ASSIST2009 metrics are question-level (late-fusion mean, as in pykt); the other datasets are row-level.
- Each notebook runs a leakage test that must print 0 for every variant.

## Main results (test AUC, %, 3 seeds)

| Model | ASSIST2009 | ASSIST2012 | ASSIST2015 | ASSIST2017 |
|---|---|---|---|---|
| SAKT | 71.26 ± 0.24 | 69.67 | 69.17 ± 0.00 | 64.03 |
| SAINT | 69.28 ± 0.30 | 66.89 | 67.00 ± 1.71 | 68.44 |
| MSKT | 74.36 | 75.83 ± 0.05 | 70.67 ± 0.03 | 72.25 ± 0.06 |
| AKT | **78.10 ± 0.29** | **77.71 ± 0.05** | 72.31 ± 0.13 | **76.71 ± 0.12** |
| simpleKT | 77.21 ± 0.15 | 77.34 ± 0.02 | **72.43 ± 0.08** | 75.87 ± 0.11 |
| **MSKT-DF** | 77.24 ± 0.13 | 77.02 ± 0.07 | 71.79 ± 0.03 | 72.24 ± 0.07 |

MSKT-DF clearly improves on MSKT, SAKT and SAINT. AKT and simpleKT remain stronger overall. Full tables, hyperparameter searches and significance tests are in `review_analysis/results/REVIEW_RESULTS.md`.

## Running the experiments

The notebooks were run on Kaggle (NVIDIA T4). Each one clones pykt-toolkit, registers the MSKT/MSKT-DF model, preprocesses the data and trains.

1. Upload the ASSIST datasets (ASSISTments 2009 skill builder, 2012, 2015, 2017) as Kaggle datasets, and change `dataset_sources` and `id` in each `kernel-metadata.json` to your own Kaggle username.
2. Put your own Kaggle API token in `~/.kaggle/kaggle.json` (never commit it).
3. Push and run a notebook, for example:

   ```bash
   kaggle kernels push -p mskt_df
   kaggle kernels status <your-username>/mskt-df
   kaggle kernels output <your-username>/mskt-df -p results/output_df
   ```

4. To regenerate the review notebooks: `python review_analysis/build.py` (writes into the repository root by default).
5. Significance tests on downloaded outputs: `python review_analysis/significance.py <out_dir> <kernel_output_dir> ...`

Requirements: Python 3.9+, PyTorch, pykt-toolkit, numpy, pandas, scipy, scikit-learn.

## Acknowledgements

Built on [pykt-toolkit](https://github.com/pykt-team/pykt-toolkit). MSKT is by Zhou et al. (2025). AKT and simpleKT baselines use the pykt implementations.
