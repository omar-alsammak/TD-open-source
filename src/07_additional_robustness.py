"""Additional robustness checks requested in peer-review style appraisal (added after the primary analysis; the
primary specification is unchanged). Writes results/results_additional_robustness.json.

 A. Censored LOC: (i) add a cap indicator (300 analysed files reached) to the adjustment set;
    (ii) restrict to repositories that did NOT reach the 300-file cap (LOC then covers the whole analysed code base).
 B. Alternative adjustment sets (DML-PLM, AIPW, parametric logit AME with HC3 SE).
 C. Alternative inference for the PSM ATT: matched-pair randomization (sign-flip) test, paired-difference SE,
    and sensitivity to the caliper.
Treatment (within-language median of the full sample), outcome and estimators are those of 01_primary_analysis.py.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import td_common as m
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from scipy import stats
import statsmodels.api as sm

SEED = 42
df = m.load_and_prepare(m.DATA)
df['capped'] = (df.files_analyzed >= 300).astype(int)
R = {}

def psm(sub, cols, caliper=0.2, full=False):
    X = StandardScaler().fit_transform(sub[cols].values); Tt = sub.treated.values; Yy = sub.outcome.values
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(X, Tt)
    e = np.clip(lr.predict_proba(X)[:, 1], 1e-4, 1-1e-4); le = np.log(e/(1-e))
    ti = np.where(Tt == 1)[0]; ci = np.where(Tt == 0)[0]; cal = caliper*np.std(le)
    D = np.abs(le[ti][:, None]-le[ci][None, :]); a, b = np.where(D <= cal); order = np.argsort(D[a, b], kind='stable')
    ut, uc = set(), set(); mt, mc = [], []
    for k in order:
        t_, c_ = ti[a[k]], ci[b[k]]
        if t_ in ut or c_ in uc: continue
        ut.add(t_); uc.add(c_); mt.append(t_); mc.append(c_)
    mt, mc = np.array(mt, int), np.array(mc, int)
    d = Yy[mt]-Yy[mc]
    return (float(d.mean()), len(mt), d) if full else float(d.mean())

def _gb(Xtr, ytr, Xte):
    if len(np.unique(ytr)) < 2: return np.full(len(Xte), float(ytr[0]))
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

def aipw(sub, cols):
    Xc = StandardScaler().fit_transform(sub[cols].values); T = sub.treated.values; Y = sub.outcome.values
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    strat = T   # same folds as 01_primary_analysis.py; _gb() falls back to the arm mean if a training arm has one class
    mu1 = np.zeros(len(sub)); mu0 = np.zeros(len(sub)); pr = np.zeros(len(sub))
    for tr, te in kf.split(Xc, strat):
        i1 = tr[T[tr] == 1]; i0 = tr[T[tr] == 0]
        mu1[te] = _gb(Xc[i1], Y[i1], Xc[te])
        mu0[te] = _gb(Xc[i0], Y[i0], Xc[te])
        pr[te] = LogisticRegression(C=1.0, max_iter=1000).fit(Xc[tr], T[tr]).predict_proba(Xc[te])[:, 1]
    pr = np.clip(pr, .05, .95)
    sc = mu1-mu0+T*(Y-mu1)/pr-(1-T)*(Y-mu0)/(1-pr)
    se = sc.std(ddof=1)/np.sqrt(len(sc))
    return dict(ate=float(sc.mean()), se=float(se), ci=[float(sc.mean()-1.96*se), float(sc.mean()+1.96*se)], p=float(2*stats.norm.sf(abs(sc.mean()/se))))

def plm(sub, cols, dcol='debt_ratio_z'):
    Xs = StandardScaler().fit_transform(sub[cols].values); Dv = sub[dcol].values; Y = sub.outcome.values
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED); Dr = np.zeros(len(sub)); Yr = np.zeros(len(sub))
    for tr, te in kf.split(Xs):
        Dr[te] = Dv[te]-Ridge(alpha=1.0).fit(Xs[tr], Dv[tr]).predict(Xs[te]); Yr[te] = Y[te]-Ridge(alpha=1.0).fit(Xs[tr], Y[tr]).predict(Xs[te])
    th = Dr@Yr/(Dr@Dr); s = Dr*(Yr-th*Dr); se = np.sqrt(np.mean(s**2)/(np.mean(Dr**2)**2)/len(sub))
    return dict(theta=float(th), se=float(se), ci=[float(th-1.96*se), float(th+1.96*se)], p=float(2*stats.norm.sf(abs(th/se))))

def logit_ame(sub, cols):
    X = sm.add_constant(sub[['treated']+cols].astype(float)); Xs = X.copy()
    for c in cols: Xs[c] = (Xs[c]-Xs[c].mean())/Xs[c].std()
    f = sm.Logit(sub.outcome.values, Xs).fit(disp=0, cov_type='HC3')
    X1 = Xs.copy(); X1['treated'] = 1; X0 = Xs.copy(); X0['treated'] = 0
    p1 = f.predict(X1); p0 = f.predict(X0); ame = float((p1-p0).mean())
    # delta-method SE via bootstrap of the coefficient draw (parametric)
    rng = np.random.default_rng(SEED); draws = rng.multivariate_normal(f.params.values, f.cov_params().values, 4000); a = []
    for b in draws:
        z1 = X1.values@b; z0 = X0.values@b; a.append(np.mean(1/(1+np.exp(-z1))-1/(1+np.exp(-z0))))
    return dict(ame=ame, ci=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))], p_coef=float(f.pvalues['treated']))

# ---------- A. censored LOC ----------
A = {}
A['n_capped'] = int(df.capped.sum()); A['n_uncapped'] = int((1-df.capped).sum())
A['uncapped_by_language'] = df[df.capped == 0].groupby('language').size().to_dict()
A['capped_by_treatment'] = pd.crosstab(df.capped, df.treated).to_dict()
A['capped_by_outcome'] = pd.crosstab(df.capped, df.outcome).to_dict()
A['success_rate_capped'] = float(df[df.capped == 1].outcome.mean()); A['success_rate_uncapped'] = float(df[df.capped == 0].outcome.mean())
A['corr_capped_treated'] = float(np.corrcoef(df.capped, df.treated)[0, 1])
base = ['loc', 'complexity_avg', 'project_age']; withl = ['loc', 'complexity_avg', 'lang_java', 'project_age']   # column order of 01_primary_analysis.py (CF_COLS)
cap_cols = base+['capped']
bs = []
rng = np.random.default_rng(SEED)
def boot_psm(sub, cols, nb=2000):
    r = np.random.default_rng(SEED); out = []
    for _ in range(nb):
        s = sub.sample(n=len(sub), replace=True, random_state=int(r.integers(0, 2**31-1))).reset_index(drop=True)
        if s.treated.sum() < 5 or (1-s.treated).sum() < 5: continue
        try: a = psm(s, cols)
        except Exception: continue
        if not np.isnan(a): out.append(a)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
a, n, _ = psm(df, cap_cols, full=True); A['with_cap_indicator'] = dict(psm=dict(att=a, n_matched=n, ci=boot_psm(df, cap_cols)),
    dml=plm(df, withl+['capped']), aipw=aipw(df, withl+['capped']))
u = df[df.capped == 0].reset_index(drop=True)
A['uncapped_subsample'] = dict(n=len(u), n_treated=int(u.treated.sum()), n_failure=int((1-u.outcome).sum()),
    failure_by_treatment=[int(((1-u.outcome)[u.treated == 1]).sum()), int(((1-u.outcome)[u.treated == 0]).sum())],
    raw_gap_success=float(u[u.treated == 1].outcome.mean()-u[u.treated == 0].outcome.mean()),
    dml=plm(u, withl), aipw=aipw(u, withl), logit=logit_ame(u, base+['lang_java']))
cp = df[df.capped == 1].reset_index(drop=True)
A['capped_subsample'] = dict(n=len(cp), n_treated=int(cp.treated.sum()), n_failure=int((1-cp.outcome).sum()),
    raw_gap_success=float(cp[cp.treated == 1].outcome.mean()-cp[cp.treated == 0].outcome.mean()), dml=plm(cp, withl), aipw=aipw(cp, withl))
R['A_censored_loc'] = A

# ---------- B. alternative adjustment sets ----------
sets = {'none (unadjusted)': [], 'LOC': ['loc'], 'project age': ['project_age'], 'complexity': ['complexity_avg'],
        'LOC + age': ['loc', 'project_age'], 'LOC + complexity': ['loc', 'complexity_avg'],
        'LOC + complexity + age (primary, + language)': ['loc', 'complexity_avg', 'lang_java', 'project_age'],
        'primary + cap indicator': ['loc', 'complexity_avg', 'lang_java', 'project_age', 'capped'],
        'primary + files analysed': ['loc', 'complexity_avg', 'lang_java', 'project_age', 'files_analyzed']}
B = {}
for name, cols in sets.items():
    row = {}
    if cols:
        row['dml'] = plm(df, cols); row['aipw'] = aipw(df, cols); row['logit'] = logit_ame(df, cols)
    else:
        Y = df.outcome.values; T = df.treated.values; d = Y[T == 1].mean()-Y[T == 0].mean()
        se = np.sqrt(Y[T == 1].var(ddof=1)/(T == 1).sum()+Y[T == 0].var(ddof=1)/(T == 0).sum())
        row['raw'] = dict(diff=float(d), ci=[float(d-1.96*se), float(d+1.96*se)])
    B[name] = row
R['B_adjustment_sets'] = B

# ---------- C. PSM alternative inference ----------
att, n, d = psm(df, base, full=True)
C = dict(att=att, n_pairs=n)
C['pair_outcomes'] = dict(both_success=int(((d == 0)).sum()), treated_fail_control_success=int((d == -1).sum()), treated_success_control_fail=int((d == 1).sum()))
se_pair = d.std(ddof=1)/np.sqrt(n); C['paired_se'] = float(se_pair); C['paired_ci'] = [float(att-1.96*se_pair), float(att+1.96*se_pair)]
C['paired_t_p'] = float(stats.ttest_1samp(d, 0).pvalue)
nd = int((d == -1).sum()); np_ = int((d == 1).sum())
C['mcnemar_exact_p'] = float(stats.binomtest(nd, nd+np_, 0.5).pvalue) if nd+np_ > 0 else None
# randomization (sign-flip) test on matched pairs: under H0 of no effect within a pair, the sign of the pair difference is exchangeable
rng = np.random.default_rng(SEED); B_ = 100000; signs = rng.choice([-1, 1], size=(B_, n)); stat = (signs*d).mean(axis=1)
C['sign_flip_p'] = float((np.sum(np.abs(stat) >= abs(att))+1)/(B_+1))
# caliper sensitivity
cs = {}
for c in [0.1, 0.2, 0.3, 0.5, 1.0]:
    a, nn, dd = psm(df, base, caliper=c, full=True); s = dd.std(ddof=1)/np.sqrt(nn)
    cs[str(c)] = dict(att=a, n_pairs=nn, paired_ci=[float(a-1.96*s), float(a+1.96*s)])
C['caliper_sensitivity'] = cs
# matching WITH language exact restriction (match within language)
pairs = []
for l in df.language.unique():
    sub = df[df.language == l].reset_index(drop=True); a, nn, dd = psm(sub, base, full=True); pairs.append(dd)
dd = np.concatenate(pairs); s = dd.std(ddof=1)/np.sqrt(len(dd))
C['exact_language_matching'] = dict(att=float(dd.mean()), n_pairs=int(len(dd)), paired_ci=[float(dd.mean()-1.96*s), float(dd.mean()+1.96*s)])
R['C_psm_inference'] = C

json.dump(R, open(m.RESULTS/'results_additional_robustness.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
