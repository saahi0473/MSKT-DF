# MSKT-DF+ (AKT/simpleKT features) on ASSIST2017: results, 26 Nov 2026

This experiment is separate from the main project. The MSKT-DF code, its results and the paper were not changed.
Protocol: the same pykt split as the review runs, fold-0 validation, maxlen 200, early stopping on validation AUC
with a 50-epoch cap, seeds 42, 3407 and 2024, row-level test metrics. The variant is chosen by mean validation AUC.

| Variant | Mean valid AUC | Test AUC (mean ± sd) | Test ACC |
|---|---|---|---|
| R1 retriever + MLP head | 72.10 | 72.06 ± 0.16 | 69.48 |
| R1 retriever + MLP, no difficulty | 73.08 | 73.00 ± 0.14 | 69.20 |
| R1 2 retriever blocks | 72.24 | 72.10 ± 0.07 | 69.83 |
| R1 2 retriever blocks, no difficulty | 73.28 | 73.24 ± 0.09 | 69.38 |
| **R2 dense attention (best by validation)** | **73.98** | **73.75 ± 0.12** | 69.10 |
| R2 dense, no decoder window | 73.19 | 73.03 ± 0.13 | 69.04 |
| R2 AKT optimiser (dropout 0.2, lr 5e-4) | 72.26 | 72.23 ± 0.11 | 68.86 |
| R2 dense, no window, AKT optimiser | 71.70 | 71.59 ± 0.06 | 69.48 |
| *Existing: MSKT-DF without difficulty* | | 73.23 ± 0.06 | 69.55 |
| *Existing: AKT* | | **76.71 ± 0.12** | 71.64 |
| *Existing: simpleKT* | | 75.87 ± 0.11 | 70.86 |

Even averaging the predictions of the best MSKT-DF+ variant and AKT (seeds 42/3407/2024: 76.53, 76.77, 76.62) does not beat AKT alone (76.75, 76.81, 76.58).

Conclusion: borrowing AKT's retriever, its MLP head and its decay adds at most +0.5 AUC on ASSIST2017. The +0.5 comes from turning off MSKT's sparse attention, and the variants were tuned on ASSIST2017 validation data. The gap to AKT (about 3 AUC) stays.
Recommendation: do not adopt. Keep the paper's honest framing.
Outputs: MSKT_kaggle/output_dfplus_assist2017_k1..k4/. Code: mskt_dfplus_model.py and build_dfplus.py (argument 3 = round).
