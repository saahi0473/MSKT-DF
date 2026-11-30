"""Per-student significance tests for the MSKT-DF paper (review round, Nov 2026).

Usage:  python significance.py <out_dir> <kernel_output_dir> [<kernel_output_dir> ...]

Each kernel output dir is a downloaded Kaggle output (results_<tag>.json + preds/). For every dataset, MSKT-DF (full)
is compared with every other model trained with the SAME seed (default 42) on the SAME test positions:

* Wilcoxon signed-rank test over per-student AUC (students whose test answers contain both classes), two-sided.
* Paired cluster bootstrap over students (B resamples) of the difference in overall test AUC -> 95% CI and p.
* Holm correction over the comparisons within each dataset.

ASSIST2009 uses the question-level (late-fusion mean) predictions, exactly like the reported metric; the other
datasets use pykt's row-level test predictions.
"""
import glob, gzip, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

B = int(os.environ.get("BOOT", 1000))
SEED = int(os.environ.get("SEED", 42))
REF = "MSKT-DF (full)"

def load_runs(dirs):
    runs = {}
    for d in dirs:
        for f in glob.glob(f"{d}/results_*.json"):
            for k, r in json.load(open(f)).items():
                if " tune " in r["name"] or not r.get("pred_dir"):
                    continue
                r["root"] = d
                runs[(r["name"], r["dataset"], r["seed"])] = r
    return runs

def uid_maps(dirs, ds):
    row = q = None
    for d in dirs:
        f = f"{d}/preds/{ds}_test_uid.csv"
        if row is None and os.path.exists(f): row = pd.read_csv(f).set_index("row")["uid"]
        f = f"{d}/preds/{ds}_qtest_orirow_uid.csv"
        if q is None and os.path.exists(f): q = pd.read_csv(f).set_index("orirow")["uid"]
    return row, q

def load_preds(r, rowmap, qmap):
    """-> DataFrame(key, uid, t, y); key identifies the test position so models can be aligned."""
    p = f"{r['root']}/{r['pred_dir']}"
    qf = f"{p}/qid_test_question_predictions.txt.gz"
    if qmap is not None and os.path.exists(qf):
        df = pd.read_csv(gzip.open(qf, "rt"), sep="\t", usecols=["orirow", "qidx", "late_trues", "late_mean"])
        df["uid"] = df.orirow.map(qmap)
        df["key"] = df.orirow.astype(str) + "_" + df.qidx.astype(str)
        return pd.DataFrame(dict(key=df.key, uid=df.uid, t=df.late_trues.astype(int), y=df.late_mean.astype(float)))
    z = np.load(f"{p}/qid_test_predictions.txt.npz")
    rows = z["row"]
    occ = pd.Series(rows).groupby(rows).cumcount().values           # position within the sequence row
    return pd.DataFrame(dict(key=[f"{a}_{b}" for a, b in zip(rows, occ)], uid=rowmap.loc[rows].values,
                             t=z["t"].astype(int), y=z["y"].astype(float)))

def per_student_auc(df):
    g = df.groupby("uid")
    ok = g.t.transform(lambda s: s.nunique() == 2)
    return df[ok].groupby("uid").apply(lambda s: roc_auc_score(s.t, s.y), include_groups=False)

def boot(t, ya, yb, uid, rng):
    codes, uniq = pd.factorize(uid)
    idx_by = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    d0 = roc_auc_score(t, ya) - roc_auc_score(t, yb)
    diffs = np.empty(B)
    n = len(uniq)
    for b in range(B):
        pick = rng.integers(0, n, n)
        ix = np.concatenate([idx_by[i] for i in pick])
        diffs[b] = roc_auc_score(t[ix], ya[ix]) - roc_auc_score(t[ix], yb[ix])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return d0, lo, hi, max(p, 1.0 / B)

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); out[i] = run
    return out

def main(out_dir, dirs):
    os.makedirs(out_dir, exist_ok=True)
    runs = load_runs(dirs)
    rng = np.random.default_rng(0)
    rows = []
    for ds in sorted({k[1] for k in runs}):
        if (REF, ds, SEED) not in runs:
            print("no", REF, "for", ds); continue
        rowmap, qmap = uid_maps(dirs, ds)
        ref = load_preds(runs[(REF, ds, SEED)], rowmap, qmap)
        ref_auc = per_student_auc(ref)
        block = []
        for (name, d, s), r in sorted(runs.items()):
            if d != ds or s != SEED or name == REF: continue
            oth = load_preds(r, rowmap, qmap)
            m = ref.merge(oth, on="key", suffixes=("_a", "_b"))
            assert len(m) == len(ref) == len(oth), f"{ds} {name}: test positions do not align ({len(ref)} vs {len(oth)})"
            assert (m.t_a == m.t_b).all() and (m.uid_a == m.uid_b).all(), f"{ds} {name}: labels/students differ"
            oth_auc = per_student_auc(oth)
            common = ref_auc.index.intersection(oth_auc.index)
            diff = ref_auc[common] - oth_auc[common]
            w = wilcoxon(ref_auc[common], oth_auc[common], zero_method="wilcox", alternative="two-sided")
            d0, lo, hi, pb = boot(m.t_a.values, m.y_a.values, m.y_b.values, m.uid_a.values, rng)
            block.append(dict(dataset=ds, comparison=f"{REF} vs {name}", seed=SEED, n_students=len(common),
                              n_positions=len(m), students_better=int((diff > 0).sum()),
                              mean_student_auc_diff=round(100 * diff.mean(), 2), median_student_auc_diff=round(100 * diff.median(), 2),
                              wilcoxon_p=w.pvalue, overall_auc_diff=round(100 * d0, 2),
                              boot_ci95=f"[{100 * lo:.2f}, {100 * hi:.2f}]", boot_p=pb))
            print(block[-1], flush=True)
        if block:
            for col in ["wilcoxon_p", "boot_p"]:
                adj = holm([b[col] for b in block])
                for b, a in zip(block, adj): b[col + "_holm"] = a
            rows += block
    res = pd.DataFrame(rows)
    res.to_csv(f"{out_dir}/significance_seed{SEED}.csv", index=False)
    print(res.to_string(index=False))
    return res

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
