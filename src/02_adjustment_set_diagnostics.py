import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import td_common as m
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
df=m.load_and_prepare(m.DATA)
Y=df.outcome.values; T=df.treated.values; lang=df.language.values
out={}
# ---------- 1. placebo (within-language) ----------
real=Y[T==0].mean()-Y[T==1].mean()
rng=np.random.default_rng(42); B=10000; cnt=0; fx=[]
idx_by={l:np.where(lang==l)[0] for l in np.unique(lang)}
for _ in range(B):
    Tp=T.copy()
    for l,ix in idx_by.items(): Tp[ix]=rng.permutation(T[ix])
    e=Y[Tp==0].mean()-Y[Tp==1].mean(); fx.append(e)
fx=np.array(fx); p=(np.sum(np.abs(fx)>=abs(real))+1)/(B+1)
out['placebo']=dict(real=float(real),p_b1=float(p),raw_count=int(np.sum(np.abs(fx)>=abs(real))),perm_sd=float(fx.std()))
# ---------- 2. PSM variants ----------
def psm(sub,cols,seed=42,caliper_mult=0.2):
    X=sub[cols].values; Tt=sub.treated.values; Yy=sub.outcome.values
    Xs=StandardScaler().fit_transform(X)
    lr=LogisticRegression(C=1.0,max_iter=1000,random_state=seed).fit(Xs,Tt)
    e=np.clip(lr.predict_proba(Xs)[:,1],1e-4,1-1e-4); le=np.log(e/(1-e))
    ti=np.where(Tt==1)[0]; ci=np.where(Tt==0)[0]; cal=caliper_mult*np.std(le)
    D=np.abs(le[ti][:,None]-le[ci][None,:])
    a,b=np.where(D<=cal); d=D[a,b]; order=np.argsort(d,kind='stable')
    ut,uc=set(),set(); mt,mc=[],[]
    for k in order:
        t_,c_=ti[a[k]],ci[b[k]]
        if t_ in ut or c_ in uc: continue
        ut.add(t_);uc.add(c_);mt.append(t_);mc.append(c_)
    mt,mc=np.array(mt,int),np.array(mc,int)
    att=float(np.mean(Yy[mt]-Yy[mc])) if len(mt) else np.nan
    auc=roc_auc_score(Tt,e)
    return att,mt,mc,e,auc,Xs,Tt
def smd(a,b): return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2+1e-9)
sets={'baseline(loc,cx,bugs,smells)':['loc','complexity_avg','bugs_per_kloc','smells_per_kloc'],
      'no_bugs_smells(loc,cx)':['loc','complexity_avg'],
      'loc_cx_age':['loc','complexity_avg','project_age'],
      'loc_only':['loc']}
out['psm']={}
for name,cols in sets.items():
    att,mt,mc,e,auc,Xs,Tt=psm(df,cols)
    r=np.random.default_rng(42); boots=[]
    for _ in range(2000):
        s=df.sample(n=len(df),replace=True,random_state=int(r.integers(0,2**31-1))).reset_index(drop=True)
        if s.treated.sum()<5 or (1-s.treated).sum()<5: continue
        a,*_=psm(s,cols)
        if not np.isnan(a): boots.append(a)
    lo,hi=np.percentile(boots,[2.5,97.5])
    smds=[abs(smd(Xs[mt,i],Xs[mc,i])) for i in range(len(cols))]
    out['psm'][name]=dict(n_matched=int(len(mt)),n_treated=int(Tt.sum()),att=att,ci=[float(lo),float(hi)],ps_auc=float(auc),
        max_smd_after=float(max(smds)),share_e_in_05_95=float(np.mean((e>.05)&(e<.95))),
        e_treated_mean=float(e[Tt==1].mean()),e_control_mean=float(e[Tt==0].mean()))
# ---------- 3. DML variants ----------
kf=KFold(n_splits=5,shuffle=True,random_state=42)
def plm(Dv,cols):
    Xs=StandardScaler().fit_transform(df[cols].values)
    Dr=np.zeros(len(df)); Yr=np.zeros(len(df))
    for tr,te in kf.split(Xs):
        Dr[te]=Dv[te]-Ridge(alpha=1.0).fit(Xs[tr],Dv[tr]).predict(Xs[te])
        Yr[te]=Y[te]-Ridge(alpha=1.0).fit(Xs[tr],Y[tr]).predict(Xs[te])
    th=Dr@Yr/(Dr@Dr); sc=Dr*(Yr-th*Dr); se=np.sqrt(np.mean(sc**2)/(np.mean(Dr**2)**2)/len(df))
    return dict(theta=float(th),se=float(se),p=float(2*stats.norm.sf(abs(th/se))),
                ci=[float(th-1.96*se),float(th+1.96*se)],resid_share=float(np.var(Dr)/np.var(Dv)))
dsets={'base(loc,cx,bugs,smells,lang)':m.CONFOUNDERS,
       'no_bugs_smells(loc,cx,lang)':['loc','complexity_avg','lang_java'],
       'no_bs+age':['loc','complexity_avg','lang_java','project_age'],
       'unadjusted_lang_only':['lang_java']}
out['dml']={}
for n,c in dsets.items():
    out['dml'][n]=dict(debt_ratio_z=plm(df.debt_ratio_z.values,c),td_minutes_z=plm(df.td_minutes_z.values,c))
# ---------- 4. DR-learner variants + subgroup ATE ----------
def dr(cols,seed=42):
    Xs=StandardScaler().fit_transform(df[cols].values)
    kf2=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    mu1=np.zeros(len(df));mu0=np.zeros(len(df));pr=np.zeros(len(df))
    for tr,te in kf2.split(Xs,T):
        i1=tr[T[tr]==1];i0=tr[T[tr]==0]
        mu1[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=seed).fit(Xs[i1],Y[i1]).predict_proba(Xs[te])[:,1]
        mu0[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=seed).fit(Xs[i0],Y[i0]).predict_proba(Xs[te])[:,1]
        pr[te]=LogisticRegression(C=1.0,max_iter=1000).fit(Xs[tr],T[tr]).predict_proba(Xs[te])[:,1]
    raw=pr.copy(); pr=np.clip(pr,.05,.95)
    sc=mu1-mu0+T*(Y-mu1)/pr-(1-T)*(Y-mu0)/(1-pr)
    rf=RandomForestRegressor(n_estimators=500,max_depth=5,min_samples_leaf=5,random_state=seed).fit(Xs,sc)
    return sc,rf.predict(Xs),raw
cfsets={'base(+age)':m.CONFOUNDERS+['project_age'],'no_bugs_smells':['loc','complexity_avg','lang_java','project_age']}
out['cf']={}
for n,c in cfsets.items():
    sc,hat,raw=dr(c)
    se=sc.std()/np.sqrt(len(sc))
    res=dict(ate=float(sc.mean()),se=float(se),ci=[float(sc.mean()-1.96*se),float(sc.mean()+1.96*se)],p=float(2*stats.norm.sf(abs(sc.mean()/se))),
             score_sd=float(sc.std()),score_min=float(sc.min()),score_max=float(sc.max()),share_score_outside_pm1=float(np.mean(np.abs(sc)>1)),
             rf_pred_sd=float(hat.std()),rf_pred_min=float(hat.min()),rf_pred_max=float(hat.max()),
             ps_raw_outside_05_95=float(np.mean((raw<.05)|(raw>.95))),ps_raw_min=float(raw.min()),ps_raw_max=float(raw.max()))
    if n.startswith('base'):
        groups={}
        loc=df['loc'].values
        for nm,mask in {'loc<=median':loc<=np.median(loc),'loc>median':loc>np.median(loc),
                        'loc_tercile1':loc<=np.percentile(loc,33.3),'loc_tercile2':(loc>np.percentile(loc,33.3))&(loc<=np.percentile(loc,66.7)),'loc_tercile3':loc>np.percentile(loc,66.7),
                        'Java':lang=='Java','Python':lang=='Python'}.items():
            s=sc[mask]; g=s.std(ddof=1)/np.sqrt(len(s))
            groups[nm]=dict(n=int(mask.sum()),ate=float(s.mean()),se=float(g),ci=[float(s.mean()-1.96*g),float(s.mean()+1.96*g)])
        lo=sc[loc<=np.median(loc)]; hi=sc[loc>np.median(loc)]
        dif=lo.mean()-hi.mean(); sed=np.sqrt(lo.var(ddof=1)/len(lo)+hi.var(ddof=1)/len(hi))
        groups['small_minus_large']=dict(diff=float(dif),se=float(sed),p=float(2*stats.norm.sf(abs(dif/sed))))
        res['subgroups']=groups
    out['cf'][n]=res
json.dump(out,open(m.RESULTS/'results_adjustment_diagnostics.json','w'),indent=1)
print(json.dumps(out,indent=1))
