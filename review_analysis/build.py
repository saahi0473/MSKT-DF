"""Build the Kaggle notebooks for the review experiments from the existing mskt-df notebook."""
import json, os, copy, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT
ref = json.load(open(f"{ROOT}/mskt_df/mskt-df.ipynb"))
pad_nb = json.load(open(f"{ROOT}/padding/mskt-padding-diagnostic.ipynb"))
S = lambda c: "".join(c["source"])
REF = [S(c) for c in ref["cells"]]

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}
def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}

# --------------------------------------------------------------------------- extra pykt patches
PATCH_EXTRA = r'''
# ---- review experiments: extra pykt patches (safe to re-run) ----
# a) AKT / simpleKT entry scripts: allow --num_epochs and --batch_size
for f in ["wandb_akt_train.py", "wandb_simplekt_train.py"]:
    p = os.path.join(REPO, "examples", f)
    s = open(p).read()
    if "--num_epochs" not in s:
        assert "    args = parser.parse_args()" in s, f + " layout changed"
        s = s.replace("    args = parser.parse_args()",
                      '    parser.add_argument("--num_epochs", type=int, default=200)\n'
                      '    parser.add_argument("--batch_size", type=int, default=64)\n'
                      '    args = parser.parse_args()', 1)
        open(p, "w").write(s); print("patched :", f)

# b) evaluate(): also save (sequence row, prediction, label) for every scored position -> <save_path>.npz
#    (row = row index in test_sequences.csv, which carries the student uid). Used for per-student significance tests.
def patch_dump(full):
    if "_dump_rows" in full: return full
    i0 = full.index("\ndef evaluate(")
    i1 = full.index("\ndef ", i0 + 5)
    return full[:i0] + _patch_dump(full[i0:i1]) + full[i1:]
def _patch_dump(s):
    a ="        y_trues = []\n        y_scores = []\n"
    assert s.count(a) == 1, "evaluate() layout changed (y_trues)"
    s = s.replace(a, a + "        _dump_rows, _dump_row0 = [], 0\n", 1)
    b = "            t = torch.masked_select(rshft, sm).detach().cpu()\n"
    assert s.count(b) == 1, "evaluate() layout changed (masked_select)"
    s = s.replace(b, b + "            _dump_rows.append(torch.masked_select(torch.arange(sm.shape[0], device=sm.device).unsqueeze(1)"
                         ".expand_as(sm) + _dump_row0, sm).cpu().numpy()); _dump_row0 += sm.shape[0]\n", 1)
    d = '            if save_path != "":\n                result = save_cur_predict_result('
    assert s.count(d) == 1, "evaluate() layout changed (text dump)"
    s = s.replace(d, '            if False:   # slow text dump, replaced by the npz below\n                result = save_cur_predict_result(', 1)
    c = "        ps = np.concatenate(y_scores, axis=0)\n"
    assert s.count(c) == 1, "evaluate() layout changed (ps)"
    s = s.replace(c, c + "        if save_path != \"\":\n"
                         "            np.savez_compressed(save_path + \".npz\", row=np.concatenate(_dump_rows), y=ps, t=ts)\n", 1)
    return s
edit(os.path.join(REPO, "pykt/models/evaluate_model.py"), patch_dump)

# c) pykt bug: wandb_predict passes save_test_path positionally into evaluate()'s `rel` slot, so nothing is saved
def patch_predict_call(s):
    a = "testauc, testacc = evaluate(model, test_loader, model_name, save_test_path)"
    if a in s:
        s = s.replace(a, "testauc, testacc = evaluate(model, test_loader, model_name, save_path=save_test_path)", 1)
    assert "save_path=save_test_path" in s, "wandb_predict layout changed"
    return s
edit(os.path.join(REPO, "examples/wandb_predict.py"), patch_predict_call)
'''

# --------------------------------------------------------------------------- data cell with dataset filter
def data_cell(need, pad_stats=False):
    src = REF[8] if not pad_stats else S(pad_nb["cells"][10])
    head, *blocks = src.split("# ---- ")
    out = head.replace('ALL_CSV = glob.glob("/kaggle/input/**/*.csv", recursive=True)',
                       'ALL_CSV = glob.glob("/kaggle/input/**/*.csv", recursive=True)\nNEED = ' + repr(need))
    tail = ""
    for b in blocks:
        title = b.split("\n", 1)[0]
        ds = "assist" + [w for w in title.split() if w.startswith("ASSIST")][0][6:10]
        body = "# ---- " + b
        if b is blocks[-1]:   # split off trailing code after the last dataset block
            idx = body.find("\n\n\n")
            if idx == -1: idx = body.find("\npad_df")
            if idx != -1:
                body, tail = body[:idx + 1], body[idx + 1:]
        indented = "\n".join(("    " + l) if l.strip() else l for l in body.split("\n"))
        out += f"if {ds!r} in NEED:\n" + indented.rstrip() + "\n\n"
    tail = tail.replace('for ds in ["assist2009", "assist2012", "assist2015", "assist2017"]:', "for ds in NEED:")
    out += tail
    out += '''
# student id of every test row (for per-student significance tests)
os.makedirs(f"{PROJECT}/preds", exist_ok=True)
for ds in NEED:
    pd.read_csv(f"{REPO}/data/{ds}/test_sequences.csv", usecols=["uid"]).to_csv(f"{PROJECT}/preds/{ds}_test_uid.csv", index_label="row")
    qf = f"{REPO}/data/{ds}/test_question_sequences.csv"
    if os.path.exists(qf) and "test_question_file" in json.load(open(CF))[ds]:
        q = pd.read_csv(qf, usecols=["uid", "orirow"])
        q["orirow"] = q.orirow.str.split(",").str[0].astype(int)
        q.drop_duplicates("orirow").to_csv(f"{PROJECT}/preds/{ds}_qtest_orirow_uid.csv", index=False)
'''
    return out

# --------------------------------------------------------------------------- helpers
HELPERS = r'''import subprocess, re, time, hashlib, shutil, numpy as np, pandas as pd
T0 = time.time()
RES_PATH = f"{PROJECT}/results_{TAG}.json"
RUNS = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}
PRED = f"{PROJECT}/preds"; os.makedirs(PRED, exist_ok=True)
SCRIPTS = {"sakt": "wandb_sakt_train.py", "saint": "wandb_saint_train.py", "mskt": "wandb_mskt_train.py",
           "akt": "wandb_akt_train.py", "simplekt": "wandb_simplekt_train.py"}

def _run(cmd, log_path, show=("Start training", "Error", "Traceback")):
    lines = []
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, shell=True, cwd=EX, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTHONPATH": REPO})
        for line in p.stdout:
            log.write(line); lines.append(line)
            if line.startswith(show): print("   ", line.rstrip()[:150], flush=True)
        p.wait()
    if p.returncode != 0:
        print("".join(lines[-30:])); raise RuntimeError(f"failed, see {log_path}")
    return lines

def hp_id(model, hp):
    return model + "_" + hashlib.md5(json.dumps(hp, sort_keys=True).encode()).hexdigest()[:8]

def run(name, dataset, model, seed, hp, dump=True):
    """Train + test one model. Runs with identical (model, hp, dataset, seed) are trained only once."""
    key = f"{name}|{dataset}|seed{seed}"
    if key in RUNS: return RUNS[key]
    tag = f"{hp_id(model, hp)}_{dataset}_seed{seed}"
    same = [r for r in RUNS.values() if r.get("tag") == tag]
    if same:                                   # e.g. the tuning run of the selected config = final seed-42 run
        RUNS[key] = dict(same[0], key=key, name=name); json.dump(RUNS, open(RES_PATH, "w"), indent=1)
        return RUNS[key]
    hours = (time.time() - T0) / 3600
    if hours > BUDGET_H:
        print("time budget reached, skipping", key); return None
    args = dict(dataset_name=dataset, model_name=model, emb_type="qid", fold=0, seed=seed, **hp)
    arg_str = " ".join(f"--{k}={v}" for k, v in args.items())
    print(f"[{hours:.2f} h] {key}", flush=True); t = time.time()
    out = _run(f"python {SCRIPTS[model]} {arg_str} --use_wandb=0 --add_uuid=0 --save_dir=saved_model", f"{SAVE}/{tag}_train.log")
    ckpt = next(re.search(r"save_dir: (.*?), dataset_name", l).group(1) for l in out if l.startswith("Start training model"))
    i = max(i for i, l in enumerate(out) if l.startswith("fold\tmodelname"))
    v = out[i + 1].rstrip("\n").split("\t")
    out = _run(f"python wandb_predict.py --save_dir='{ckpt}' --bz=64 --use_wandb=0", f"{SAVE}/{tag}_test.log", show=())
    res = eval(next(l for l in out if l.startswith("{'testauc'")), {"np": np})
    pdir = None
    if dump:
        pdir = f"preds/{tag}"; os.makedirs(f"{PROJECT}/{pdir}", exist_ok=True)
        for fn in ["qid_test_predictions.txt.npz", "qid_test_question_predictions.txt"]:
            src = f"{EX}/{ckpt}/{fn}"
            if os.path.exists(src):
                if fn.endswith(".txt"):
                    subprocess.run(f"gzip -c '{src}' > '{PROJECT}/{pdir}/{fn}.gz'", shell=True, check=True)
                else:
                    shutil.copy(src, f"{PROJECT}/{pdir}/{fn}")
    row = dict(key=key, name=name, tag=tag, dataset=dataset, model=model, seed=seed, hp=hp, pred_dir=pdir,
               validauc=float(v[7]), best_epoch=int(v[9]),
               row_auc=float(res["testauc"]), row_acc=float(res["testacc"]),
               q_auc=float(res.get("oriauclate_mean", res["testauc"])), q_acc=float(res.get("oriacclate_mean", res["testacc"])),
               minutes=round((time.time() - t) / 60, 1))
    shutil.rmtree(f"{EX}/{ckpt}", ignore_errors=True)
    RUNS[key] = row; json.dump(RUNS, open(RES_PATH, "w"), indent=1)
    print(f"    valid AUC {row['validauc']:.4f} | TEST AUC {row['q_auc']:.4f} ACC {row['q_acc']:.4f} "
          f"(row-level {row['row_auc']:.4f}) | best ep {row['best_epoch']} | {row['minutes']} min", flush=True)
    return row

def tune(label, model, base, grid, dataset="assist2009", seed=42):
    """Small one-factor-at-a-time search; pick the config with the best VALIDATION AUC (test is never used)."""
    rows = []
    for g in grid:
        hp = dict(base, **g)
        try:
            r = run(f"{label} tune {json.dumps(g, sort_keys=True)}", dataset, model, seed, hp)
        except Exception as e:
            print("TUNE RUN FAILED:", g, e); r = None
        if r: rows.append((r["validauc"], g, hp))
    best = max(rows, key=lambda x: x[0])
    sel = dict(label=label, model=model, dataset=dataset, seed=seed, chosen=best[1], hp=best[2],
               validauc={json.dumps(g, sort_keys=True): v for v, g, _ in rows})
    json.dump(sel, open(f"{PROJECT}/selection_{label.replace(' ', '_')}.json", "w"), indent=1)
    print(f"{label}: chosen {best[1]} (valid AUC {best[0]:.4f})")
    return best[2]

def plan(items):
    for p in items:
        try:
            run(*p)
        except Exception as e:
            print("RUN FAILED:", p[0], p[1], p[3], e)

TUNED = dict(emb_size=256, num_attn_heads=8, n_enc_blocks=3, n_dec_blocks=2, dropout=0.3, learning_rate=5e-4,
             batch_size=64, num_epochs=30, sparse_factor=5, decoder_window=50, use_distil=1,
             use_sparse_attn=1, use_generative_decoder=1)
SAKT_HP = dict(dropout=0.3, emb_size=256, learning_rate=1e-3, num_attn_heads=8, num_en=2, num_epochs=30)
SAINT_HP = dict(dropout=0.2, emb_size=256, learning_rate=1e-3, num_attn_heads=8, n_blocks=4, num_epochs=30)
DF = dict(TUNED, use_rasch=1, use_forget=1, use_gate=1)
# AKT / simpleKT: pykt reference architectures; 50-epoch cap (pykt early stopping, patience 10) so the
# slower lr=1e-4 configs are not cut short.
AKT_BASE = dict(d_model=256, d_ff=512, num_attn_heads=8, n_blocks=4, dropout=0.2, learning_rate=1e-4, num_epochs=50, batch_size=64)
SKT_BASE = dict(d_model=256, d_ff=256, num_attn_heads=4, n_blocks=2, dropout=0.1, learning_rate=1e-4, num_epochs=50, batch_size=64)
AKT_GRID = [{}, dict(dropout=0.1), dict(learning_rate=5e-4), dict(n_blocks=2, dropout=0.1)]
SKT_GRID = [{}, dict(dropout=0.2), dict(learning_rate=5e-4), dict(learning_rate=1e-3)]
DF_GRID = [{}, dict(learning_rate=1e-3), dict(learning_rate=2.5e-4), dict(dropout=0.2), dict(dropout=0.4),
           dict(emb_size=128), dict(decoder_window=20), dict(decoder_window=100)]

def load_selection(label):
    f = glob.glob(f"/kaggle/input/**/selection_{label.replace(' ', '_')}.json", recursive=True)
    assert f, f"attach the kernel that wrote selection_{label}.json"
    return json.load(open(f[0]))["hp"]
print("already done:", list(RUNS))
'''

SUMMARY = r'''df = pd.DataFrame(RUNS.values())
df = df[~df.name.str.contains(" tune ")] if len(df) else df
def pm(x):
    x = x * 100
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"
if len(df):
    tab = df.groupby(["dataset", "name"], sort=False).agg(n=("seed", "count"), acc=("q_acc", pm), auc=("q_auc", pm),
                                                          best_epoch=("best_epoch", "mean")).reset_index()
    tab.to_csv(f"{PROJECT}/results_{TAG}_table.csv", index=False)
    pd.set_option("display.width", 250); print(tab.to_string(index=False))
print(f"total {(time.time() - T0) / 3600:.2f} h")
'''

CLEANUP = r'''# keep the output small: logs + results + predictions only
os.makedirs(f"{PROJECT}/logs", exist_ok=True)
for f in glob.glob(f"{SAVE}/*.log"):
    shutil.copy(f, f"{PROJECT}/logs/")
shutil.rmtree(REPO, ignore_errors=True)
for f in ["mskt.py"]:
    if os.path.exists(f"{PROJECT}/{f}"): os.remove(f"{PROJECT}/{f}")
print(subprocess.run(f"du -sh {PROJECT}; ls {PROJECT}", shell=True, capture_output=True, text=True).stdout)
'''

def notebook(title_md, tag, budget, need, run_src, leak=True):
    cells = [md(title_md), md(REF[1]), code(REF[2]), code(REF[3]), md(REF[4]), code(REF[5]),
             code(REF[6] + PATCH_EXTRA), md("## 3. Data"), code(data_cell(need))]
    if leak:
        cells += [md(REF[9]), code(REF[10])]
    cells += [md("## 5. Helpers"), code(f'TAG = "{tag}"\nBUDGET_H = {budget}\n' + HELPERS),
              md("## 6. Runs (each finished run is saved to the results json immediately)"), code(run_src),
              md("## 7. Summary"), code(SUMMARY), md("## 8. Clean-up"), code(CLEANUP)]
    nb = copy.deepcopy(ref); nb["cells"] = cells
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    return nb

DS4 = ["assist2015", "assist2009", "assist2017", "assist2012"]
DATASETS_META = ["deepika0473/assist2015-full", "deepika0473/assist2009-skill-builder-dataset",
                 "deepika0473/assist2017-full", "nicolaswattiez/skillbuilder-data-2009-2010"]

def meta(slug, kernel_sources=()):
    return {"id": f"deepika0473/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": DATASETS_META, "competition_sources": [],
            "kernel_sources": list(kernel_sources)}

def save(folder, slug, nb, kernel_sources=()):
    d = f"{OUT}/{folder}"; os.makedirs(d, exist_ok=True)
    json.dump(nb, open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump(meta(slug, kernel_sources), open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("wrote", f"{d}/{slug}.ipynb")

SMALL = ["assist2009", "assist2015", "assist2017"]

# ---- A: AKT + simpleKT (tuning on ASSIST2009, 3 seeds on 2009/2015/2017) ----
A_RUN = r'''AKT_HP = tune("AKT", "akt", AKT_BASE, AKT_GRID)
SKT_HP = tune("simpleKT", "simplekt", SKT_BASE, SKT_GRID)
P = []
for s in [42, 3407, 2024]:
    for ds in ["assist2009", "assist2017", "assist2015"]:
        P += [("AKT", ds, "akt", s, AKT_HP), ("simpleKT", ds, "simplekt", s, SKT_HP)]
plan(P)
'''
save("review_akt_simplekt", "mskt-review-akt-simplekt", notebook(
    "# Review experiments A: AKT and simpleKT baselines\n\nSame protocol as all earlier runs (pykt student split, fold 0 "
    "validation, maxlen 200, early stopping on validation, threshold 0.5). Each baseline gets a small search on ASSIST2009 "
    "(seed 42, chosen by **validation** AUC), then 3 seeds on ASSIST2009/2015/2017. ASSIST2012 runs in kernel C. "
    "Per-position test predictions are saved for the significance tests.",
    "akt_simplekt", 11.0, SMALL, A_RUN, leak=False))

# ---- B: MSKT-DF search + finals + prediction dumps for MSKT/SAKT/SAINT ----
B_RUN = r'''DF_HP = tune("MSKT-DF", "mskt", DF, DF_GRID)
NODIFF = dict(DF_HP, use_rasch=0)
P = []
for s in [42, 3407, 2024]:
    P += [("MSKT-DF (full)", ds, "mskt", s, DF_HP) for ds in ["assist2009", "assist2017", "assist2015"]]
P += [("MSKT-DF - difficulty", "assist2017", "mskt", s, NODIFF) for s in [42, 3407, 2024]]
for ds in ["assist2009", "assist2017", "assist2015"]:     # seed-42 re-runs of earlier models, to save their predictions
    P += [("MSKT", ds, "mskt", 42, TUNED), ("SAKT", ds, "sakt", 42, SAKT_HP), ("SAINT", ds, "saint", 42, SAINT_HP)]
plan(P)
'''
save("review_df_tune", "mskt-review-df-tune", notebook(
    "# Review experiments B: MSKT-DF hyperparameter search + prediction dumps\n\nMSKT-DF gets its own small "
    "one-factor-at-a-time search on ASSIST2009 (seed 42, 8 configs, chosen by **validation** AUC), the same budget "
    "and protocol used for MSKT. The chosen config is then run with 3 seeds on ASSIST2009/2015/2017, plus the "
    "'MSKT-DF without difficulty' variant on ASSIST2017. MSKT, SAKT and SAINT are re-run once (seed 42, earlier "
    "settings) only to save their per-position predictions for the significance tests.",
    "df_tune", 11.0, SMALL, B_RUN))

# ---- C: everything on ASSIST2012 (needs A and B selections) ----
C1_RUN = r'''DF_HP = load_selection("MSKT-DF")
P = [("MSKT-DF (full)", "assist2012", "mskt", s, DF_HP) for s in [42, 3407, 2024]]
P += [("MSKT", "assist2012", "mskt", 42, TUNED), ("SAKT", "assist2012", "sakt", 42, SAKT_HP), ("SAINT", "assist2012", "saint", 42, SAINT_HP)]
plan(P)
'''
C2_RUN = r'''AKT_HP = load_selection("AKT"); SKT_HP = load_selection("simpleKT")
P = []
for s in [42, 3407, 2024]:
    P += [("AKT", "assist2012", "akt", s, AKT_HP), ("simpleKT", "assist2012", "simplekt", s, SKT_HP)]
plan(P)
'''
save("review_2012_df", "mskt-review-2012-df", notebook(
    "# Review experiments C1: ASSIST2012, MSKT-DF (selected config, 3 seeds) + seed-42 MSKT/SAKT/SAINT with predictions",
    "2012_df", 11.3, ["assist2012"], C1_RUN), ["deepika0473/mskt-review-df-tune"])
save("review_2012_akt", "mskt-review-2012-akt", notebook(
    "# Review experiments C2: ASSIST2012, AKT and simpleKT (selected configs, 3 seeds)",
    "2012_akt", 11.3, ["assist2012"], C2_RUN, leak=False), ["deepika0473/mskt-review-akt-simplekt"])

# ---- D: padding diagnostic, extra seeds ----
def padding_nb(seed):
    nb = copy.deepcopy(pad_nb)
    cells = nb["cells"]
    src0 = S(cells[0]).replace("(1 seed per run, seed 42, same settings as our main runs)",
                               f"(seed {seed}; together with the earlier seed-42 run this gives 3 seeds)")
    cells[0]["source"] = src0
    h = S(cells[14]).replace("BUDGET_H = 10.5", "BUDGET_H = 11.3")
    cells[14]["source"] = h
    plan_src = S(cells[16])
    plan_src = plan_src.replace(", 42, TUNED, True)", f", {seed}, TUNED, True)").replace(", 42, SAKT_HP, True)", f", {seed}, SAKT_HP, True)") \
                       .replace(", 42, SAINT_HP, True)", f", {seed}, SAINT_HP, True)")
    plan_src = plan_src.replace('PLAN.append(("MSKT normal training, padding scored only at test", "assist2015", "mskt", 42, TUNED, False))\n', "")
    assert f"{seed}, TUNED" in plan_src and "normal training" not in plan_src.split("for p in PLAN")[0].split("# extra")[0] + ""
    cells[16]["source"] = plan_src
    cells.append(md("## 9. Clean-up"))
    cells.append(code(CLEANUP.replace("shutil.copy", "import shutil; shutil.copy", 1)))
    for c in cells:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    return nb
for seed in [3407, 2024]:
    save(f"review_padding_s{seed}", f"mskt-review-padding-s{seed}", padding_nb(seed))
