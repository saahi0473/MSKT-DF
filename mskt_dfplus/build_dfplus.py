"""Build the MSKT-DF+ Kaggle notebooks (separate from all earlier experiments; nothing existing is modified)."""
import json, sys, copy, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
OUT = sys.argv[1] if len(sys.argv) > 1 else ROOT
src = open(f"{ROOT}/review_analysis/build.py").read()
src = src.split("# ---- A: AKT + simpleKT")[0]          # definitions only, no notebook writes
G = {"__name__": "b", "sys": type("S", (), {"argv": ["x", ROOT, OUT]})}
exec("import json, os, copy\n" + src.replace("import json, os, copy, sys\n", ""), G)
code, md, notebook, save = G["code"], G["md"], G["notebook"], G["save"]

model_src = open(f"{ROOT}/mskt_dfplus/mskt_dfplus_model.py").read()
# cell 5 = %%writefile mskt.py ; cell 6 = registration + train script
G["REF"][5] = "%%writefile {PROJECT}/mskt.py\n" + model_src
c6 = G["REF"][6]
a = '    parser.add_argument("--use_time", type=int, default=1)\n'
assert c6.count(a) == 1
G["REF"][6] = c6.replace(a, a + '    parser.add_argument("--use_retriever", type=int, default=0)\n'
                                '    parser.add_argument("--use_mlp_head", type=int, default=0)\n'
                                '    parser.add_argument("--n_ret_blocks", type=int, default=1)\n')
c10 = G["REF"][10]
a = "for flags in [{}, dict(use_rasch=1), dict(use_forget=1), dict(use_gate=1), dict(use_rasch=1, use_forget=1, use_gate=1)]:"
assert c10.count(a) == 1
_F = "dict(use_rasch=1, use_forget=1, use_gate=1"
G["REF"][10] = c10.replace(a, "for flags in [{}, " + _F + "), " + _F + ", use_retriever=1), " + _F + ", use_retriever=1, use_mlp_head=1), "
                           + _F + ", use_retriever=1, use_mlp_head=1, n_ret_blocks=2), dict(use_forget=1, use_gate=1, use_retriever=1, use_mlp_head=1)]:")

# MSKT-DF selected config from the review search (lr 1e-3), 50-epoch cap like AKT/simpleKT
PRE = r'''DF_HP = dict(TUNED, use_rasch=1, use_forget=1, use_gate=1, learning_rate=1e-3, num_epochs=50)
PLUS = dict(DF_HP, use_retriever=1, use_mlp_head=1)
CONFIGS = {CFGS}
P = []
for s in [42, 3407, 2024]:
    for name, hp in CONFIGS.items():
        P.append((name, DATASET, "mskt", s, hp))
plan(P)
'''
def run_src(cfgs, ds):
    return f'DATASET = "{ds}"\n' + PRE.replace("{CFGS}", cfgs)

K1 = '{"MSKT-DF+ (retriever+MLP)": PLUS, "MSKT-DF+ (retriever+MLP) - difficulty": dict(PLUS, use_rasch=0)}'
K2 = '{"MSKT-DF+ (2 retriever blocks)": dict(PLUS, n_ret_blocks=2), "MSKT-DF+ (2 retriever blocks) - difficulty": dict(PLUS, n_ret_blocks=2, use_rasch=0)}'
TITLE = ("# MSKT-DF+ ({part}): AKT/simpleKT features added to MSKT-DF\n\nSeparate experiment; the MSKT-DF code and results are "
         "unchanged. MSKT-DF+ adds an AKT-style knowledge encoder + question-conditioned knowledge retriever and AKT's MLP "
         "prediction head (flags default off). Same protocol as the review runs: pykt student split, fold 0 validation, "
         "maxlen 200, early stopping on validation AUC (50-epoch cap, as for AKT/simpleKT), seeds 42/3407/2024. "
         "The variant is chosen by mean **validation** AUC across the 4 configs in kernels 1 and 2; test is never used for the choice.")
# round 2 (after round 1 showed the retriever alone does not close the gap): dense attention / no decoder window,
# and AKT's optimiser settings (dropout 0.2, lr 5e-4). Base = best round-1 config by validation (2 blocks, no difficulty).
B2 = "dict(PLUS, n_ret_blocks=2, use_rasch=0"
K3 = '{"MSKT-DF+ R2 dense": ' + B2 + ', use_sparse_attn=0), "MSKT-DF+ R2 dense, no dec window": ' + B2 + ', use_sparse_attn=0, decoder_window=0)}'
K4 = '{"MSKT-DF+ R2 AKT optim": ' + B2 + ', dropout=0.2, learning_rate=5e-4), "MSKT-DF+ R2 dense, no window, AKT optim": ' + B2 + ', use_sparse_attn=0, decoder_window=0, dropout=0.2, learning_rate=5e-4)}'
ds = sys.argv[2] if len(sys.argv) > 2 else "assist2017"
ROUND = sys.argv[3] if len(sys.argv) > 3 else "1"
for i, cfg in ([(1, K1), (2, K2)] if ROUND == "1" else [(3, K3), (4, K4)]):
    save(f"dfplus_{ds}_k{i}", f"mskt-dfplus-{ds}-k{i}",
         notebook(TITLE.format(part=f"{ds}, kernel {i}"), f"dfplus_{ds}_k{i}", 11.3, [ds], run_src(cfg, ds)))
