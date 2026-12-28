"""Sensitivity to extreme values: re-run the primary analysis after capping seven variables at
Q1-3*IQR / Q3+3*IQR (the rule used in the separate predictive pipelines, see legacy/).

Two variants: capping pooled across languages (as in the legacy pipeline) and capping within language.
Writes results/results_primary_capped_pooled.json and results/results_primary_capped_within.json.
The treatment assignment (within-language median split) is checked to be unchanged.
"""
import os, subprocess, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import td_common as m

COLS = ['bugs_per_kloc','smells_per_kloc','total_issues_per_kloc','complexity_avg',
        'technical_debt_minutes','debt_ratio','loc']

def cap(s):
    q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1
    return s.clip(q1 - 3*i, q3 + 3*i)

df = pd.read_csv(m.DATA)
base_treated = m.load_and_prepare(m.DATA).treated
derived = m.ROOT / "data" / "derived"; derived.mkdir(exist_ok=True)
for tag, by in [("pooled", None), ("within", "language")]:
    d = df.copy(); changed = 0
    for c in COLS:
        new = d.groupby(by)[c].transform(cap) if by else cap(d[c])
        changed += int((new != d[c]).sum()); d[c] = new
    path = derived / f"capped_{tag}.csv"; d.to_csv(path, index=False)
    same = (m.load_and_prepare(path).treated == base_treated).all()
    print(f"[{tag}] values altered: {changed}; treatment assignment unchanged: {same}")
    env = dict(os.environ, TD_DATA=str(path), TD_TAG=f"_capped_{tag}")
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "01_primary_analysis.py")], env=env, check=True,
                   stdout=subprocess.DEVNULL)
