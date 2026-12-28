"""Sensitivity of the estimates to the choice of nuisance learners: (A) honest causal forest (EconML),
(B) AIPW with 3 outcome x 2 propensity models, (C) partially linear DML with 4 nuisance learners."""
import sys, json, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import td_common as m
from sklearn.linear_model import LogisticRegression, Ridge, LassoCV
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from scipy import stats
SEED=42
df=m.load_and_prepare(m.DATA); Y=df.outcome.values; T=df.treated.values
COLS=['loc','complexity_avg','lang_java','project_age']; X=StandardScaler().fit_transform(df[COLS].values); loc=df['loc'].values
R={}
# ---- A: real causal forest (econml CausalForestDML, honest)
from econml.dml import CausalForestDML
cf=CausalForestDML(model_y=GradientBoostingRegressor(n_estimators=100,max_depth=2,random_state=SEED),
    model_t=LogisticRegression(C=1.0,max_iter=1000),discrete_treatment=True,n_estimators=2000,min_samples_leaf=5,max_depth=None,
    honest=True,cv=5,random_state=SEED)
cf.fit(Y,T,X=X)
ai=cf.ate_inference(X=X); ate=float(np.ravel(ai.mean_point)[0]); lo,hi=[float(np.ravel(v)[0]) for v in ai.conf_int_mean()]
pv=float(np.ravel(ai.pvalue())[0]) if hasattr(ai,'pvalue') else np.nan
tau=cf.effect(X).ravel(); q=np.percentile(loc,[33.333,66.667])
def sub(mask):
    i=cf.effect_inference(X[mask]); r=i.population_summary(); return dict(n=int(mask.sum()),ate=float(np.ravel(r.mean_point)[0]),ci=[float(np.ravel(v)[0]) for v in r.conf_int_mean()])
lang=df.language.values
R['causal_forest']=dict(ate=ate,ci=[lo,hi],p=pv,tau_sd=float(tau.std()),tau_min=float(tau.min()),tau_max=float(tau.max()),
   importances=dict(zip(COLS,[float(v) for v in cf.feature_importances_])),
   sub={'LOC lowest third':sub(loc<=q[0]),'LOC middle third':sub((loc>q[0])&(loc<=q[1])),'LOC highest third':sub(loc>q[1]),'Java':sub(lang=='Java'),'Python':sub(lang=='Python')})
# ---- B: AIPW with different first-stage learners
kf=StratifiedKFold(5,shuffle=True,random_state=SEED)
omods={'GB':lambda:GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=SEED),
       'RF':lambda:RandomForestClassifier(n_estimators=500,min_samples_leaf=5,random_state=SEED),
       'Logistic':lambda:LogisticRegression(C=1.0,max_iter=1000)}
pmods={'Logistic':lambda:LogisticRegression(C=1.0,max_iter=1000),'GB':lambda:GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=SEED)}
R['aipw']={}
for on,of in omods.items():
  for pn,pf in pmods.items():
    mu1=np.zeros(len(df));mu0=np.zeros(len(df));pr=np.zeros(len(df))
    for tr,te in kf.split(X,T):
        i1=tr[T[tr]==1];i0=tr[T[tr]==0]
        mu1[te]=of().fit(X[i1],Y[i1]).predict_proba(X[te])[:,1]; mu0[te]=of().fit(X[i0],Y[i0]).predict_proba(X[te])[:,1]
        pr[te]=pf().fit(X[tr],T[tr]).predict_proba(X[te])[:,1]
    pr=np.clip(pr,.05,.95); sc=mu1-mu0+T*(Y-mu1)/pr-(1-T)*(Y-mu0)/(1-pr); se=sc.std(ddof=1)/np.sqrt(len(sc))
    R['aipw'][f'outcome={on}, propensity={pn}']=dict(ate=float(sc.mean()),ci=[float(sc.mean()-1.96*se),float(sc.mean()+1.96*se)],p=float(2*stats.norm.sf(abs(sc.mean()/se))))
# ---- C: partially linear DML with different nuisance learners
kf2=KFold(5,shuffle=True,random_state=SEED)
learners={'Ridge':lambda:Ridge(alpha=1.0),'Lasso':lambda:LassoCV(cv=5,random_state=SEED),
 'RandomForest':lambda:RandomForestRegressor(n_estimators=500,min_samples_leaf=5,random_state=SEED),
 'GradientBoosting':lambda:GradientBoostingRegressor(n_estimators=200,max_depth=2,learning_rate=0.05,random_state=SEED)}
def plm(D,mk):
    Dr=np.zeros(len(df));Yr=np.zeros(len(df))
    for tr,te in kf2.split(X):
        Dr[te]=D[te]-mk().fit(X[tr],D[tr]).predict(X[te]); Yr[te]=Y[te]-mk().fit(X[tr],Y[tr]).predict(X[te])
    th=Dr@Yr/(Dr@Dr); sc=Dr*(Yr-th*Dr); se=np.sqrt(np.mean(sc**2)/(np.mean(Dr**2)**2)/len(df))
    return dict(theta=float(th),se=float(se),p=float(2*stats.norm.sf(abs(th/se))),ci=[float(th-1.96*se),float(th+1.96*se)])
R['dml']={n:dict(debt_ratio=plm(df.debt_ratio_z.values,f),debt_minutes=plm(df.td_minutes_z.values,f)) for n,f in learners.items()}
json.dump(R,open(m.RESULTS/'results_learner_sensitivity.json','w'),indent=1)
print(json.dumps(R,indent=1))
