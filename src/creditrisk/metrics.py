from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,brier_score_loss,log_loss

def probs(p): return np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)

def rank_indices(p,ids,seed=42):
    # Stable deterministic tie key unrelated to outcomes. IDs are audit-only.
    ids=np.asarray(ids,dtype=np.uint64)
    tie=ids*np.uint64(11400714819323198485)+np.uint64(seed)
    return np.lexsort((tie,-np.asarray(p)))

def top_capture(y,p,ids,fraction):
    y=np.asarray(y,dtype=int); k=max(1,int(np.ceil(len(y)*fraction)))
    idx=rank_indices(p,ids)[:k]
    return {"fraction":fraction,"n_flagged":k,"capture":float(y[idx].sum()/y.sum()),"precision":float(y[idx].mean()),"lift":float(y[idx].mean()/y.mean())}

def metric_dict(y,p):
    y=np.asarray(y,dtype=int);p=probs(p)
    if len(y)==0 or len(np.unique(y))<2: raise ValueError("Both labels required")
    auc=roc_auc_score(y,p);fpr,tpr,_=roc_curve(y,p)
    return dict(n=len(y),events=int(y.sum()),prevalence=float(y.mean()),ap=float(average_precision_score(y,p)),
                roc_auc=float(auc),gini=float(2*auc-1),ks=float(np.max(tpr-fpr)),
                brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),
                mean_predicted=float(p.mean()),observed_to_predicted=float(y.mean()/p.mean()))

def screen(y,p,threshold,amount=None):
    y=np.asarray(y,dtype=int);p=np.asarray(p)
    flag=p>=threshold
    tp=int(np.sum(flag&(y==1)));fp=int(np.sum(flag&(y==0)))
    tn=int(np.sum(~flag&(y==0)));fn=int(np.sum(~flag&(y==1)))
    def r(n,d):return float(n/d) if d else None
    out=dict(threshold=float(threshold),flagged=int(flag.sum()),flagged_share=float(flag.mean()),
             tp=tp,fp=fp,tn=tn,fn=fn,precision=r(tp,tp+fp),recall=r(tp,tp+fn),
             specificity=r(tn,tn+fp),fpr=r(fp,fp+tn),fnr=r(fn,fn+tp),
             accuracy=r(tp+tn,len(y)),retained_share=float((~flag).mean()),retained_observed_chargeoff_rate=r(fn,fn+tn))
    if amount is not None:
        amount=np.asarray(amount,dtype=float)
        out["observed_charged_off_principal_proxy_capture"]=r(amount[flag&(y==1)].sum(),amount[y==1].sum())
    return out

def reliability(y,p,bins=10):
    p=probs(p);y=np.asarray(y)
    frame=pd.DataFrame({"y":y,"p":p,"bin":np.minimum((p*bins).astype(int),bins-1)})
    return frame.groupby("bin").agg(n=("y","size"),events=("y","sum"),observed=("y","mean"),predicted=("p","mean")).reset_index()

def wilson(events,n,z=1.95996398454):
    n=np.asarray(n,dtype=float);p=np.asarray(events)/n
    denom=1+z*z/n
    ctr=(p+z*z/(2*n))/denom;half=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/denom
    return ctr-half,ctr+half
