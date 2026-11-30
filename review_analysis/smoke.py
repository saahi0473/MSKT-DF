"""Execute a built notebook locally on CPU with tiny synthetic data and 1-epoch runs."""
import json, sys, os, re, subprocess
nbp, work, need = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
os.makedirs(work, exist_ok=True)
nb = json.load(open(nbp))
G = {}
SHRINK = '''
for _d in [TUNED, SAKT_HP, SAINT_HP, DF, AKT_BASE, SKT_BASE]:
    _d["num_epochs"] = 1
    for k in ["emb_size", "d_model"]:
        if k in _d: _d[k] = 32
    if "d_ff" in _d: _d["d_ff"] = 32
DF.update(emb_size=32); TUNED.update(emb_size=32)
DF_GRID[:] = DF_GRID[:2]; AKT_GRID[:] = AKT_GRID[:2]; SKT_GRID[:] = SKT_GRID[:2]
_plan = plan
def plan(items):
    return _plan([p for p in items if p[1] in NEED and p[3] in (42, 3407)])
'''
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    s = s.replace('PROJECT = "/kaggle/working"', f'PROJECT = "{work}"')
    s = s.replace('assert torch.cuda.is_available(), "No GPU attached"', "")
    s = s.replace('torch.cuda.get_device_name(0)', '"cpu"')
    s = re.sub(r'!git clone -q https://github.com/pykt-team/pykt-toolkit.git "\{REPO\}"',
               'subprocess.run(f"cp -r /tmp/claude-0/pykt-gh {REPO}", shell=True, check=True)', s)
    s = s.replace('!pip install -q -e "{REPO}"', 'subprocess.run(f"pip install -q --no-deps -e {REPO}", shell=True)')
    s = s.replace("NEED = ['assist2009', 'assist2015', 'assist2017']", f"NEED = {need!r}")
    s = s.replace("NEED = ['assist2012']", f"NEED = {need!r}")
    if s.startswith("%%writefile"):
        first, body = s.split("\n", 1)
        path = first.split(" ", 1)[1].replace("{PROJECT}", work)
        open(path, "w").write(body); continue
    if "BUDGET_H" in s and "def run(" in s:
        s = s + SHRINK
    if "load_selection(" in s:
        s = s.replace('glob.glob(f"/kaggle/input/**/selection_', 'glob.glob(f"' + os.path.dirname(work) + '/**/selection_')
    s = "import subprocess\n" + s
    print(f"===== cell {i}", flush=True)
    exec(compile(s, f"cell{i}", "exec"), G)
