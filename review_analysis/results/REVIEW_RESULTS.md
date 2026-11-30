# Review experiments: table-ready results (final, 26 Nov 2026)

All four datasets are final.

Protocol for every new run is unchanged from the paper: pykt student-level split (20% test students, fold 0 validation), maxlen 200, early stopping on validation AUC, threshold 0.5. ASSIST2009 uses question-level (late-fusion mean) metrics, the other datasets row-level. Metrics are in %, mean ± sample sd over seeds 42, 3407, 2024.

## 1. Main comparison (new Table III rows)

| Model | ASSIST2009 ACC | ASSIST2009 AUC | ASSIST2012 ACC | ASSIST2012 AUC | ASSIST2015 ACC | ASSIST2015 AUC | ASSIST2017 ACC | ASSIST2017 AUC |
|---|---|---|---|---|---|---|---|---|
| SAKT (earlier, 3 seeds; 2012/2017 1–2 seeds) | 69.88 ± 0.17 | 71.26 ± 0.24 | 71.92 | 69.67 | 74.07 ± 0.03 | 69.17 ± 0.00 | 65.45 | 64.03 |
| SAINT (earlier) | 68.98 ± 0.66 | 69.28 ± 0.30 | 71.34 | 66.89 | 73.77 ± 0.23 | 67.00 ± 1.71 | 64.25 | 68.44 |
| MSKT (earlier, leak-free) | 70.93 | 74.36 | 74.59 ± 0.03 | 75.83 ± 0.05 | 74.58 ± 0.01 | 70.67 ± 0.03 | 69.56 ± 0.04 | 72.25 ± 0.06 |
| **AKT (new)** | **73.69 ± 0.15** | **78.10 ± 0.29** | **75.69 ± 0.09** | **77.71 ± 0.05** | **75.15 ± 0.06** | 72.31 ± 0.13 | **71.64 ± 0.07** | **76.71 ± 0.12** |
| **simpleKT (new)** | 72.90 ± 0.14 | 77.21 ± 0.15 | 75.13 ± 0.09 | 77.34 ± 0.02 | 75.09 ± 0.02 | **72.43 ± 0.08** | 70.86 ± 0.09 | 75.87 ± 0.11 |
| **MSKT-DF (own search, lr 1e-3)** | 73.02 ± 0.00 | 77.24 ± 0.13 | 74.92 ± 0.08 | 77.02 ± 0.07 | 74.79 ± 0.08 | 71.79 ± 0.03 | 69.76 ± 0.16 | 72.24 ± 0.07 |
| MSKT-DF (old setting, lr 5e-4; current paper) | 72.69 ± 0.19 | 76.79 ± 0.22 | 75.16 ± 0.01 | 77.08 ± 0.05 | 74.85 ± 0.07 | 71.86 ± 0.08 | 69.34 ± 0.24 | 71.86 ± 0.03 |
| MSKT-DF without difficulty (ASSIST2017 variant, lr 1e-3) | – | – | – | – | – | – | 69.55 ± 0.23 | 73.23 ± 0.06 |

**Key finding:** AKT and simpleKT (Rasch-based) outperform MSKT-DF in overall AUC on all four datasets. On ASSIST2009, 2012 and 2015 the gap is ≤0.9 AUC points (MSKT-DF ties simpleKT on 2009 and is within 0.3 of it on 2012); on ASSIST2017 it is ~4.5 points. Note that on ASSIST2012 the tuned lr 1e-3 is slightly worse than the old lr 5e-4 (77.02 vs 77.08). MSKT-DF remains clearly better than MSKT, SAKT and SAINT. Our AKT/simpleKT numbers on ASSIST2009 are in line with the pykt benchmark papers (AKT ≈78.5, simpleKT ≈77.4 AUC as I recall them; please check against the pykt/simpleKT papers before citing), so they look credible.

## 2. Hyperparameter searches (all on ASSIST2009, seed 42, chosen by validation AUC; test never used)

| Model | Configs tried (one factor at a time) | Chosen | Valid AUC |
|---|---|---|---|
| MSKT-DF | base (lr 5e-4, dropout 0.3, emb 256, window 50); lr 1e-3; lr 2.5e-4; dropout 0.2; dropout 0.4; emb 128; window 20; window 100 | **lr 1e-3** | 84.72 (base 84.37) |
| AKT | d_model 256, d_ff 512, 8 heads, 4 blocks, dropout 0.2, lr 1e-4; dropout 0.1; lr 5e-4; 2 blocks + dropout 0.1 | **lr 5e-4** | 85.32 |
| simpleKT | d_model 256, d_ff 256, 4 heads, 2 blocks, dropout 0.1, lr 1e-4; dropout 0.2; lr 5e-4; lr 1e-3 | **base (lr 1e-4)** | 84.70 |

Epoch caps: MSKT/MSKT-DF/SAKT/SAINT 30 (as in the paper); AKT/simpleKT 50 (pykt early stopping, patience 10) so the slower lr 1e-4 configs are not cut short. This favours the baselines, the conservative direction.

Note: the ablation table (Table IV) was run with the old MSKT-DF setting (lr 5e-4). Either keep it and say so, or re-run it at lr 1e-3.

## 3. Significance tests (seed 42; MSKT-DF (full, lr 1e-3) vs each model on identical test positions)

Per-student AUC uses students whose test answers contain both classes. Wilcoxon = two-sided signed-rank test over per-student AUC. Bootstrap = 1000 paired resamples of students, difference in overall test AUC. Holm correction within each dataset. Positive = MSKT-DF better.

| Dataset | MSKT-DF vs | Students | Mean / median per-student ΔAUC | Wilcoxon p (Holm) | Overall ΔAUC [95% CI] | Bootstrap p (Holm) |
|---|---|---|---|---|---|---|
| ASSIST2009 | MSKT | 668 | +2.23 / +3.01 | 1.6e-9 | +2.99 [2.56, 3.38] | 0.005 |
| ASSIST2009 | SAKT | 668 | +8.55 / +7.12 | 1.1e-29 | +5.98 [5.15, 6.74] | 0.005 |
| ASSIST2009 | SAINT | 668 | +13.66 / +11.98 | 1.3e-53 | +7.69 [6.78, 8.61] | 0.005 |
| ASSIST2009 | AKT | 668 | −1.16 / −0.50 | 6.7e-4 | −0.61 [−0.92, −0.31] | 0.005 |
| ASSIST2009 | simpleKT | 668 | −1.01 / 0.00 | 0.025 | 0.00 [−0.32, 0.36] | 0.95 (n.s.) |
| ASSIST2012 | MSKT | 5009 | +1.59 / +1.23 | 4.7e-104 | +1.15 [1.08, 1.22] | 0.005 |
| ASSIST2012 | SAKT | 5009 | +12.47 / +10.00 | <1e-300 | +7.31 [7.09, 7.54] | 0.005 |
| ASSIST2012 | SAINT | 5009 | +22.43 / +18.96 | <1e-300 | +9.82 [9.54, 10.12] | 0.005 |
| ASSIST2012 | AKT | 5009 | +0.18 / 0.00 | 5.8e-3 | −0.67 [−0.74, −0.61] | 0.005 |
| ASSIST2012 | simpleKT | 5009 | +0.17 / 0.00 | 0.090 (n.s.) | −0.38 [−0.44, −0.32] | 0.005 |
| ASSIST2015 | MSKT | 3149 | +2.55 / +1.49 | 4.9e-61 | +1.11 [0.94, 1.28] | 0.005 |
| ASSIST2015 | SAKT | 3149 | +4.61 / +1.99 | 1.1e-61 | +2.61 [2.36, 2.86] | 0.005 |
| ASSIST2015 | SAINT | 3149 | +19.67 / +16.07 | <1e-300 | +6.56 [6.21, 6.89] | 0.005 |
| ASSIST2015 | AKT | 3149 | +3.14 / +0.80 | 1.8e-34 | −0.47 [−0.63, −0.31] | 0.005 |
| ASSIST2015 | simpleKT | 3149 | +2.17 / +0.39 | 1.4e-28 | −0.59 [−0.76, −0.42] | 0.005 |
| ASSIST2017 | MSKT | 341 | +0.20 / +0.27 | 0.061 (n.s.) | +0.15 [−0.02, 0.31] | 0.086 (n.s.) |
| ASSIST2017 | SAKT | 341 | +11.92 / +11.28 | 7.8e-57 | +8.26 [7.82, 8.71] | 0.006 |
| ASSIST2017 | SAINT | 341 | +3.79 / +3.69 | 1.8e-47 | +3.46 [3.19, 3.72] | 0.006 |
| ASSIST2017 | AKT | 341 | −3.60 / −2.59 | 2.5e-32 | −4.46 [−5.13, −3.76] | 0.006 |
| ASSIST2017 | simpleKT | 341 | −3.03 / −2.57 | 4.1e-37 | −3.47 [−3.94, −3.03] | 0.006 |
| ASSIST2017 | MSKT-DF without difficulty | 341 | −1.19 / −1.04 | 8.2e-22 | −0.99 [−1.20, −0.79] | 0.006 |

(Bootstrap p has a floor of 1/1000 before Holm correction.) Read-outs:
- MSKT-DF > MSKT significantly on ASSIST2009, 2012 and 2015; on ASSIST2017 the full model is not significantly better than MSKT, but the without-difficulty variant is significantly better than full MSKT-DF (by ~1 AUC point).
- ASSIST2012 and ASSIST2015 vs AKT/simpleKT: the two tests disagree. On 2012 the typical student is equal (median Δ 0) while pooled AUC favours AKT/simpleKT. On 2015 MSKT-DF has higher AUC for the typical student (Wilcoxon), but lower pooled AUC (bootstrap). Report both honestly; ASSIST2015 has many very short student histories, where per-student AUC is noisy.

Raw CSV: `review_analysis/results/significance_seed42.csv`.

## 4. Padding diagnostic over 3 seeds (seeds 42, 3407, 2024)

Every model trained and scored with padded positions included (label 0) vs. evaluated normally.

| Dataset | Padding share | Model | AUC padding excluded | AUC padding scored | ACC padding scored | Paper (MSKT) AUC |
|---|---|---|---|---|---|---|
| ASSIST2009 | 65.6% | MSKT | 73.86 ± 0.23 | 97.04 ± 0.02 | 91.66 ± 0.03 | 94.54 |
| ASSIST2009 | | SAKT | 71.27 ± 0.07 | 95.50 ± 0.04 | 89.69 ± 0.11 | |
| ASSIST2009 | | SAINT | 69.41 ± 0.35 | 96.16 ± 0.03 | 90.50 ± 0.20 | |
| ASSIST2012 | 59.9% | MSKT | 75.42 ± 0.02 | 95.84 ± 0.00 | 89.74 ± 0.00 | 88.53 |
| ASSIST2012 | | SAKT | 69.33 ± 0.12 | 94.82 ± 0.02 | 88.57 ± 0.03 | |
| ASSIST2012 | | SAINT | 71.49 ± 1.72 | 95.18 ± 0.29 | 89.11 ± 0.20 | |
| ASSIST2015 | 82.5% | MSKT | 70.01 ± 0.11 | 98.39 ± 0.01 | 95.51 ± 0.01 | 95.59 |
| ASSIST2015 | | SAKT | 68.93 ± 0.20 | 98.33 ± 0.01 | 95.42 ± 0.01 | |
| ASSIST2015 | | SAINT | 68.54 ± 0.46 | 98.31 ± 0.02 | 95.45 ± 0.02 | |
| ASSIST2017 | 14.9% | MSKT | 72.13 ± 0.17 | 78.21 ± 0.13 | 74.13 ± 0.09 | 73.16 |
| ASSIST2017 | | SAKT | 63.92 ± 0.11 | 71.74 ± 0.10 | 70.68 ± 0.03 | |
| ASSIST2017 | | SAINT | 68.71 ± 0.47 | 75.54 ± 0.36 | 72.46 ± 0.13 | |

The inflation is stable across seeds (sd ≤ 0.3 for padding-scored AUC except SAINT 2012), so the padding finding no longer rests on one seed. CSV: `review_analysis/results/padding_3seeds.csv`.

## 5. Suggested wording changes the results force

- Contributions / abstract: MSKT-DF improves MSKT by up to 2.9 AUC (2009) and beats SAKT/SAINT everywhere, but does **not** beat Rasch-based AKT/simpleKT; frame the contribution as closing most of the gap between sparse multi-scale attention and Rasch-based models, not as a new state of the art.
- ASSIST2017: report "MSKT-DF without difficulty" (73.23 ± 0.06) as the recommended variant for datasets with few, heavily attempted questions; it is significantly better than full MSKT-DF there (p < 1e-20).
- Section VI-C: the padding finding now holds over 3 seeds.

## 6. Reproducibility

Notebooks: `MSKT_kaggle/review_akt_simplekt`, `review_df_tune`, `review_2012_df`, `review_2012_akt`, `review_padding_s3407(_acct2)`, `review_padding_s2024(_acct2)`, generated by `review_analysis/build.py`. Raw outputs, logs and per-position predictions: `MSKT_kaggle/output_review_*`. Significance: `review_analysis/significance.py`.
