# -*- coding: utf-8 -*-
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "data" / "nested_teacher_features_420.csv"
OUT = ROOT / "results" / "domain_transfer"
OUT.mkdir(parents=True, exist_ok=True)
TEACHERS = ["brisque","niqe","nrqm","pi","clipiqa+","maniqa","nima","paq2piq","cnniqa","dbcnn","musiq"]
POL = {"brisque":-1,"niqe":-1,"nrqm":1,"pi":-1,"clipiqa+":1,"maniqa":1,"nima":1,"paq2piq":1,"cnniqa":1,"dbcnn":1,"musiq":1}
ALPHAS = np.logspace(-3, 3, 25)

def logistic(x, b1,b2,b3,b4,b5):
    z=np.clip(-(x-b3)/np.abs(b4),-50,50); b5=np.clip(b5,0.01,10)
    return b1+(b2-b1)/(1+np.exp(z))**b5

def met(pred,target):
    ok=np.isfinite(pred)&np.isfinite(target); p=np.asarray(pred)[ok]; t=np.asarray(target)[ok]
    b1,b2=np.percentile(t,5),np.percentile(t,95); p0=[b1,b2,np.median(p),(p.max()-p.min())/4+1e-6,1]
    try:
        popt,_=curve_fit(logistic,p,t,p0=p0,maxfev=8000,bounds=([-np.inf,-np.inf,-np.inf,1e-6,1e-6],[np.inf,np.inf,np.inf,np.inf,np.inf]))
        fit=logistic(p,*popt)
    except Exception:
        b,a=np.polyfit(p,t,1); fit=a+b*p
    return dict(n=int(len(p)), srcc=float(abs(spearmanr(p,t).statistic)), plcc=float(abs(pearsonr(fit,t)[0])), krcc=float(abs(kendalltau(p,t).statistic)), mae=float(np.mean(np.abs(fit-t))))

def prep(X, tr):
    med=np.nanmedian(X[tr],axis=0); med=np.where(np.isfinite(med),med,0.0); Xf=np.where(np.isfinite(X),X,med)
    return (Xf-Xf[tr].mean(0))/(Xf[tr].std(0)+1e-8)

def M(feat, pre):
    return np.column_stack([POL[m]*feat[f"{pre}_{m}"].astype(float).values for m in TEACHERS])

def boot(a,b,y,n=10000,seed=20261220):
    rng=np.random.RandomState(seed); idx=np.arange(len(y)); ds=np.empty(n)
    for i in range(n):
        ii=rng.randint(0,len(y),len(y)); ds[i]=abs(spearmanr(a[ii],y[ii]).statistic)-abs(spearmanr(b[ii],y[ii]).statistic)
    d0=abs(spearmanr(a,y).statistic)-abs(spearmanr(b,y).statistic)
    return d0,float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))

def main():
    feat=pd.read_csv(FEAT); y=feat.mos.values.astype(float)
    blocks={"min":M(feat,"min"),"max":M(feat,"max"),"slope":M(feat,"slope"),"rstd":M(feat,"resid_std"),"r2":M(feat,"r2")}
    pred={k:np.full(len(feat),np.nan) for k in ["nstc_full","ridge_target"]}
    for d in sorted(feat.domain.unique()):
        te=(feat.domain.values==d); tr=~te
        Z={k:prep(v,tr) for k,v in blocks.items()}
        for name,X in [("nstc_full",np.column_stack([Z["min"],Z["max"],Z["slope"],Z["rstd"],Z["r2"]])),("ridge_target",Z["min"])]:
            mdl=RidgeCV(alphas=ALPHAS).fit(X[tr],y[tr]); pred[name][te]=mdl.predict(X[te])
    rows=[]
    for name in pred:
        m=met(pred[name],y); rows.append({"model":name,**m})
    pd.DataFrame(rows).to_csv(OUT/"lodo_pooled_metrics.csv",index=False,encoding="utf-8-sig")
    d,lo,hi=boot(pred["nstc_full"],pred["ridge_target"],y)
    pd.DataFrame([{"a":"nstc_full","b":"ridge_target","delta_srcc":d,"ci_low":lo,"ci_high":hi,"n":len(y)}]).to_csv(OUT/"lodo_pooled_bootstrap.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(d,lo,hi)

if __name__=="__main__": main()
