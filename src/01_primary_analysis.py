"""Primary analysis (post hoc specification, disclosed in the paper): adjust for pre-treatment size,
complexity and project age, NOT for the components of the treatment (bugs/KLOC, smells/KLOC).

Runs: PSM (+ bootstrap, E-value), DoubleML partially linear model, doubly robust forest learner,
the over-adjusted diagnostics, the within-language permutation placebo, the cutoff sweep, the AUC
comparison. Figures 2-7 are drawn by 06_make_figures.py from the saved results.

Environment variables (used by 03_capping_sensitivity.py; defaults reproduce the paper):
  TD_DATA   path of the CSV to analyse        (default: data/final_dataset_clean.csv)
  TD_TAG    suffix for the results file name  (default: "")
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import td_common as m
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
from pathlib import Path
m.RESULTS.mkdir(exist_ok=True)
SEED=42; NB=5000
df=m.load_and_prepare(os.environ.get('TD_DATA',m.DATA))
Y=df.outcome.values; T=df.treated.values; lang=df.language.values
PSM_COLS=['loc','complexity_avg','project_age']
DML_COLS=['loc','complexity_avg','lang_java','project_age']
CF_COLS=['loc','complexity_avg','lang_java','project_age']
R={}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.6})
BLUE='#1F5FA8'; ORANGE='#D9822B'; GRAY='#8A8F98'; RED='#B23A48'

# ---------------- PSM ----------------
def psm(sub,cols,want_all=False):
    X=sub[cols].values; Tt=sub.treated.values; Yy=sub.outcome.values
    Xs=StandardScaler().fit_transform(X)
    lr=LogisticRegression(C=1.0,max_iter=1000,random_state=SEED).fit(Xs,Tt)
    e=np.clip(lr.predict_proba(Xs)[:,1],1e-4,1-1e-4); le=np.log(e/(1-e))
    ti=np.where(Tt==1)[0]; ci=np.where(Tt==0)[0]; cal=0.2*np.std(le)
    D=np.abs(le[ti][:,None]-le[ci][None,:]); a,b=np.where(D<=cal); order=np.argsort(D[a,b],kind='stable')
    ut,uc=set(),set(); mt,mc=[],[]
    for k in order:
        t_,c_=ti[a[k]],ci[b[k]]
        if t_ in ut or c_ in uc: continue
        ut.add(t_);uc.add(c_);mt.append(t_);mc.append(c_)
    mt,mc=np.array(mt,int),np.array(mc,int)
    if len(mt)==0: return (np.nan,np.nan,np.nan)+((None,)*5 if want_all else ())
    att=float(np.mean(Yy[mt]-Yy[mc]))
    if not want_all: return att,Yy[mt].mean(),Yy[mc].mean()
    return att,Yy[mt].mean(),Yy[mc].mean(),(mt,mc,e,Xs,Tt)
def smd(a,b): return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2+1e-9)
att,y1,y0,(mt,mc,e,Xs,Tt)=psm(df,PSM_COLS,True)
rng=np.random.default_rng(SEED); boots=[]; rr=[]
for _ in range(NB):
    s=df.sample(n=len(df),replace=True,random_state=int(rng.integers(0,2**31-1))).reset_index(drop=True)
    if s.treated.sum()<5 or (1-s.treated).sum()<5: continue
    a,m1,m0=psm(s,PSM_COLS)
    if not np.isnan(a):
        boots.append(a)
        if m1<1 and m0<1 and m1>0: rr.append((1-m1)/(1-m0))   # failure risk ratio treated/control
boots=np.array(boots); lo,hi=np.percentile(boots,[2.5,97.5])
before={c:float(smd(df.loc[df.treated==1,c],df.loc[df.treated==0,c])) for c in PSM_COLS}
raw_X=df[PSM_COLS].values
after={c:float(smd(raw_X[mt,i],raw_X[mc,i])) for i,c in enumerate(PSM_COLS)}
rr_obs=(1-y1)/(1-y0); rr_lo,rr_hi=np.percentile(rr,[2.5,97.5])
def evalue(r): r=max(r,1/r); return float(r+np.sqrt(r*(r-1)))
R['psm']=dict(cols=PSM_COLS,n_treated=int(Tt.sum()),n_matched=int(len(mt)),att=att,ci=[float(lo),float(hi)],n_boot_valid=int(len(boots)),
   smd_before=before,smd_after=after,max_smd_after=float(max(abs(v) for v in after.values())),ps_auc=float(roc_auc_score(Tt,e)),
   success_treated_matched=float(y1),success_control_matched=float(y0),
   fail_rr=float(rr_obs),fail_rr_ci=[float(rr_lo),float(rr_hi)],
   evalue_point=evalue(rr_obs),evalue_ci_bound=evalue(rr_lo) if rr_lo>1 else 1.0)
# ---------------- DML ----------------
kf=KFold(n_splits=5,shuffle=True,random_state=SEED)
def plm(Dv,cols):
    Xs_=StandardScaler().fit_transform(df[cols].values); Dr=np.zeros(len(df)); Yr=np.zeros(len(df))
    for tr,te in kf.split(Xs_):
        Dr[te]=Dv[te]-Ridge(alpha=1.0).fit(Xs_[tr],Dv[tr]).predict(Xs_[te]); Yr[te]=Y[te]-Ridge(alpha=1.0).fit(Xs_[tr],Y[tr]).predict(Xs_[te])
    th=Dr@Yr/(Dr@Dr); sc=Dr*(Yr-th*Dr); se=np.sqrt(np.mean(sc**2)/(np.mean(Dr**2)**2)/len(df))
    return dict(theta=float(th),se=float(se),p=float(2*stats.norm.sf(abs(th/se))),ci=[float(th-1.96*se),float(th+1.96*se)],resid_share=float(np.var(Dr)/np.var(Dv)),Dr=Dr,Yr=Yr)
d1=plm(df.debt_ratio_z.values,DML_COLS); d2=plm(df.td_minutes_z.values,DML_COLS)
full=plm(df.debt_ratio_z.values,m.CONFOUNDERS); full2=plm(df.td_minutes_z.values,m.CONFOUNDERS)
strip=lambda d:{k:v for k,v in d.items() if k not in('Dr','Yr')}
R['dml']=dict(cols=DML_COLS,debt_ratio_z=strip(d1),td_minutes_z=strip(d2),
   overadjusted=dict(cols=m.CONFOUNDERS,debt_ratio_z=strip(full),td_minutes_z=strip(full2)))
# influence of td-minutes: leave-out top-leverage points
def inf_check(dd):
    Dr,Yr=dd['Dr'],dd['Yr']; th=dd['theta']; infl=Dr*(Yr-th*Dr)/np.mean(Dr**2)
    k=np.argsort(-np.abs(infl))[:3]; keep=np.ones(len(Dr),bool); keep[k[0]]=False
    th2=Dr[keep]@Yr[keep]/(Dr[keep]@Dr[keep]); sc=Dr[keep]*(Yr[keep]-th2*Dr[keep]); se2=np.sqrt(np.mean(sc**2)/(np.mean(Dr[keep]**2)**2)/keep.sum())
    return dict(max_abs_resid=float(np.abs(Dr).max()),theta_without_top=float(th2),p_without_top=float(2*stats.norm.sf(abs(th2/se2))))
R['dml']['td_minutes_z']['influence']=inf_check(d2); R['dml']['debt_ratio_z']['influence']=inf_check(d1)
# ---------------- Forest (DR-learner) ----------------
Xc=StandardScaler().fit_transform(df[CF_COLS].values)
kf2=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
mu1=np.zeros(len(df));mu0=np.zeros(len(df));pr=np.zeros(len(df))
for tr,te in kf2.split(Xc,T):
    i1=tr[T[tr]==1];i0=tr[T[tr]==0]
    mu1[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=SEED).fit(Xc[i1],Y[i1]).predict_proba(Xc[te])[:,1]
    mu0[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=SEED).fit(Xc[i0],Y[i0]).predict_proba(Xc[te])[:,1]
    pr[te]=LogisticRegression(C=1.0,max_iter=1000).fit(Xc[tr],T[tr]).predict_proba(Xc[te])[:,1]
raw=pr.copy(); pr=np.clip(pr,.05,.95)
sc=mu1-mu0+T*(Y-mu1)/pr-(1-T)*(Y-mu0)/(1-pr)
rf=RandomForestRegressor(n_estimators=500,max_depth=5,min_samples_leaf=5,random_state=SEED).fit(Xc,sc); hat=rf.predict(Xc)
imp=pd.Series(rf.feature_importances_,index=CF_COLS).sort_values(ascending=False)
ate=sc.mean(); se=sc.std(ddof=1)/np.sqrt(len(sc))
loc=df['loc'].values; q=np.percentile(loc,[33.333,66.667]); med=np.median(loc)
masks={'LOC lowest third':loc<=q[0],'LOC middle third':(loc>q[0])&(loc<=q[1]),'LOC highest third':loc>q[1],'Java':lang=='Java','Python':lang=='Python'}
sub={}
for k,mk in masks.items():
    s=sc[mk]; g=s.std(ddof=1)/np.sqrt(len(s)); sub[k]=dict(n=int(mk.sum()),ate=float(s.mean()),se=float(g),ci=[float(s.mean()-1.96*g),float(s.mean()+1.96*g)])
lo_,hi_=sc[loc<=med],sc[loc>med]
sub['LOC at/below median']=dict(n=int(len(lo_)),ate=float(lo_.mean()),ci=[float(lo_.mean()-1.96*lo_.std(ddof=1)/np.sqrt(len(lo_))),float(lo_.mean()+1.96*lo_.std(ddof=1)/np.sqrt(len(lo_)))])
sub['LOC above median']=dict(n=int(len(hi_)),ate=float(hi_.mean()),ci=[float(hi_.mean()-1.96*hi_.std(ddof=1)/np.sqrt(len(hi_))),float(hi_.mean()+1.96*hi_.std(ddof=1)/np.sqrt(len(hi_)))])
dif=lo_.mean()-hi_.mean(); sed=np.sqrt(lo_.var(ddof=1)/len(lo_)+hi_.var(ddof=1)/len(hi_))
t3a,t3c=sc[masks['LOC lowest third']],sc[masks['LOC highest third']]
d3=t3a.mean()-t3c.mean(); sd3=np.sqrt(t3a.var(ddof=1)/len(t3a)+t3c.var(ddof=1)/len(t3c))
R['cf']=dict(cols=CF_COLS,ate=float(ate),se=float(se),ci=[float(ate-1.96*se),float(ate+1.96*se)],p=float(2*stats.norm.sf(abs(ate/se))),
   score_sd=float(sc.std(ddof=1)),score_min=float(sc.min()),score_max=float(sc.max()),share_outside_pm1=float(np.mean(np.abs(sc)>1)),
   rf_pred_sd=float(hat.std()),rf_pred_min=float(hat.min()),rf_pred_max=float(hat.max()),importances={k:float(v) for k,v in imp.items()},
   ps_share_clipped=float(np.mean((raw<.05)|(raw>.95))),subgroups=sub,
   small_vs_large_median=dict(diff=float(dif),se=float(sed),p=float(2*stats.norm.sf(abs(dif/sed)))),
   lowest_vs_highest_third=dict(diff=float(d3),se=float(sd3),p=float(2*stats.norm.sf(abs(d3/sd3)))))
# over-adjusted CF diagnostic (previous spec)
Xo=StandardScaler().fit_transform(df[m.CONFOUNDERS+['project_age']].values); prO=np.zeros(len(df)); m1o=np.zeros(len(df)); m0o=np.zeros(len(df))
for tr,te in kf2.split(Xo,T):
    i1=tr[T[tr]==1];i0=tr[T[tr]==0]
    m1o[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=SEED).fit(Xo[i1],Y[i1]).predict_proba(Xo[te])[:,1]
    m0o[te]=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=SEED).fit(Xo[i0],Y[i0]).predict_proba(Xo[te])[:,1]
    prO[te]=LogisticRegression(C=1.0,max_iter=1000).fit(Xo[tr],T[tr]).predict_proba(Xo[te])[:,1]
rawO=prO.copy(); prO=np.clip(prO,.05,.95); scO=m1o-m0o+T*(Y-m1o)/prO-(1-T)*(Y-m0o)/(1-prO)
seO=scO.std(ddof=1)/np.sqrt(len(scO))
R['cf']['overadjusted']=dict(ate=float(scO.mean()),se=float(seO),ci=[float(scO.mean()-1.96*seO),float(scO.mean()+1.96*seO)],p=float(2*stats.norm.sf(abs(scO.mean()/seO))),ps_share_clipped=float(np.mean((rawO<.05)|(rawO>.95))))
# over-adjusted PSM diagnostic
a_o,_,_,(mto,mco,eo,_,_)=psm(df,['loc','complexity_avg','bugs_per_kloc','smells_per_kloc'],True)
R['psm']['overadjusted']=dict(n_matched=int(len(mto)),att=a_o,ps_auc=float(roc_auc_score(Tt,eo)))
# ---------------- Robustness ----------------
real=Y[T==0].mean()-Y[T==1].mean()
rng=np.random.default_rng(SEED); B=10000; fx=[]
idx_by={l:np.where(lang==l)[0] for l in np.unique(lang)}
for _ in range(B):
    Tp=T.copy()
    for l,ix in idx_by.items(): Tp[ix]=rng.permutation(T[ix])
    fx.append(Y[Tp==0].mean()-Y[Tp==1].mean())
fx=np.array(fx); cnt=int(np.sum(np.abs(fx)>=abs(real))); pv=(cnt+1)/(B+1)
rngb=np.random.default_rng(SEED); bs=[]
for _ in range(NB):
    ii=rngb.integers(0,len(df),len(df)); t_,y_=T[ii],Y[ii]
    if (t_==0).sum()<5 or (t_==1).sum()<5: continue
    bs.append(y_[t_==0].mean()-y_[t_==1].mean())
bs=np.array(bs)
R['placebo']=dict(B=B,real_gap=float(real),count_ge=cnt,p=float(pv),perm_sd=float(fx.std()),gap_ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))])
sweep=[]
D=df.debt_ratio.values
for pct in [10,25,33,50,67,75,90]:
    Ta=np.zeros(len(df),int)
    for l,ix in idx_by.items(): Ta[ix]=(D[ix]>np.percentile(D[ix],pct)).astype(int)
    if Ta.sum()<10 or (1-Ta).sum()<10: continue
    eff=Y[Ta==1].mean()-Y[Ta==0].mean(); rr_=np.random.default_rng(SEED+pct); bb=[]
    for _ in range(2000):
        ii=rr_.integers(0,len(df),len(df)); t_,y_=Ta[ii],Y[ii]
        if (t_==0).sum()<5 or (t_==1).sum()<5: continue
        bb.append(y_[t_==1].mean()-y_[t_==0].mean())
    sweep.append(dict(pct=pct,effect=float(eff),ci=[float(np.percentile(bb,2.5)),float(np.percentile(bb,97.5))],n_treated=int(Ta.sum())))
R['threshold_within_language']=sweep
def auc_ci(feats,nb=2000):
    Xf=StandardScaler().fit_transform(df[feats].values); kfa=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    pr_=cross_val_predict(LogisticRegression(max_iter=1000),Xf,Y,cv=kfa,method='predict_proba')[:,1]; return pr_
mods={'TD only':['debt_ratio','bugs_per_kloc','smells_per_kloc'],'Controls only':['loc','complexity_avg','lang_java'],'Full model':['debt_ratio','bugs_per_kloc','smells_per_kloc','loc','complexity_avg','lang_java']}
oof={k:auc_ci(v) for k,v in mods.items()}; rg=np.random.default_rng(SEED); ab={k:[] for k in mods}; dd=[]
for _ in range(2000):
    ii=rg.integers(0,len(df),len(df)); y_=Y[ii]
    if y_.min()==y_.max(): continue
    a={k:roc_auc_score(y_,oof[k][ii]) for k in mods}
    for k in mods: ab[k].append(a[k])
    dd.append(a['Full model']-a['Controls only'])
R['auc']={k:dict(auc=float(roc_auc_score(Y,oof[k])),ci=[float(np.percentile(ab[k],2.5)),float(np.percentile(ab[k],97.5))]) for k in mods}
R['auc']['full_minus_controls']=dict(diff=float(roc_auc_score(Y,oof['Full model'])-roc_auc_score(Y,oof['Controls only'])),ci=[float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))])
json.dump(R,open(m.RESULTS/f"results_primary{os.environ.get('TD_TAG','')}.json",'w'),indent=1,default=float)
# Arrays needed by 06_make_figures.py (only for the paper-reproducing run, i.e. no capped variant)
if not os.environ.get('TD_TAG'):
    np.savez_compressed(m.RESULTS/'figure_data.npz', boots=boots, e=e, Tt=Tt, Dr=d1['Dr'], Yr=d1['Yr'], Y=Y, T=T, hat=hat,
                        raw=raw, fx=fx, loc=loc, resid_share_full=full['resid_share'])
print(json.dumps(R,indent=1,default=float))
