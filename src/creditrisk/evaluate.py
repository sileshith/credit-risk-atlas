"""One-time locked holdout evaluation; outputs only aggregated evidence."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score,roc_curve,precision_recall_curve
from .common import context,load_json,dump_json,sha256,table_dir
from .features import matrix,feature_names,A_NUM,A_CAT
from .models import get_part,predict_bundle
from .metrics import metric_dict,top_capture,screen,reliability,rank_indices,probs
from .scorecard import points

def psi_numeric(train,test):
    train=pd.to_numeric(train,errors="coerce");test=pd.to_numeric(test,errors="coerce")
    x=train.dropna().to_numpy()
    if len(x)==0:return 0.0
    cuts=np.unique(np.quantile(x,np.arange(.1,1,.1)));cuts=cuts[(cuts>x.min())&(cuts<x.max())]
    def counts(s):
        s=s.to_numpy(dtype=float,na_value=np.nan);valid=np.isfinite(s)
        return np.r_[np.bincount(np.searchsorted(cuts,s[valid],side="right"),minlength=len(cuts)+1),(~valid).sum()]
    a,b=counts(train),counts(test)
    pa=(a+.5)/(a.sum()+.5*len(a));pb=(b+.5)/(b.sum()+.5*len(b))
    return float(((pb-pa)*np.log(pb/pa)).sum())
def psi_category(train,test):
    a=train.fillna("MISSING").astype(str);b=test.fillna("MISSING").astype(str)
    known=set(a.value_counts()[lambda s:s>=100].index)
    a=a.where(a.isin(known),"OTHER");b=b.where(b.isin(known),"OTHER")
    cats=sorted(set(a)|set(b))
    n=a.value_counts().reindex(cats,fill_value=0).to_numpy();m=b.value_counts().reindex(cats,fill_value=0).to_numpy()
    p=(n+.5)/(n.sum()+.5*len(n));q=(m+.5)/(m.sum()+.5*len(m))
    return float(((q-p)*np.log(q/p)).sum())

def support(df,c,events="events",n="n"):
    return df[(df[n]>=c["minimum_report_group_n"])&(df[events]>=c["minimum_report_group_events"])&((df[n]-df[events])>=c["minimum_report_group_events"])].copy()

def compact_curve(x,y,name,curve):
    idx=np.unique(np.linspace(0,len(x)-1,min(250,len(x))).astype(int))
    return pd.DataFrame({"model":name,"curve":curve,"x":x[idx],"y":y[idx]})

def bootstrap_deltas(df,preds,c):
    """Paired issue-month block bootstrap; limited 12 blocks, exploratory CI."""
    rng=np.random.default_rng(c["seed"])
    month=pd.to_datetime(df.issue_date).dt.to_period("M").astype(str).to_numpy()
    y=df.y.to_numpy();blocks=[np.flatnonzero(month==x) for x in sorted(set(month))]
    comparisons=[("A_boosting","A_scorecard"),("B_boosting","A_boosting")]
    vals={k:[] for k in comparisons}
    for _ in range(c["bootstrap_replicates"]):
        idx=np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),len(blocks))])
        if len(np.unique(y[idx]))<2:continue
        ap={k:average_precision_score(y[idx],preds[k][idx]) for k in {t for pair in comparisons for t in pair}}
        for a,b in comparisons:vals[(a,b)].append(float(ap[a]-ap[b]))
    rows=[]
    for (a,b),v in vals.items():
        delta=float(average_precision_score(y,preds[a])-average_precision_score(y,preds[b]))
        lo,hi=np.quantile(v,[.025,.975])
        rows.append(dict(model_a=a,model_b=b,ap_difference=delta,ci_95_lower=float(lo),ci_95_upper=float(hi),
                         valid_replicates=len(v),month_blocks=len(blocks),seed=c["seed"],method="paired issue-month percentile bootstrap; few blocks"))
    return pd.DataFrame(rows)

def evaluate(root):
    root,c=context(root);start=time.monotonic();priv=root/"artifacts/private";tables=table_dir(root)
    done=priv/"evaluation_complete.json"
    if done.exists():raise FileExistsError("Locked evaluation already completed; do not reopen for model tuning")
    lock=load_json(priv/"model_lock.json")
    if lock["protocol_sha256"]!=sha256(root/"configs/research_protocol.json") or lock["split_manifest_sha256"]!=sha256(priv/"split_manifest.json"):
        raise RuntimeError("Protocol or partitions changed after lock")
    for m in lock["models"]:
        if m["sha256"]!=sha256(priv/(m["model"]+".joblib")):raise RuntimeError("Locked model changed")
    # No test record is loaded until ALL decision artifacts have been checked.
    h=get_part(root,"holdout");train=pd.concat([get_part(root,"train"),get_part(root,"tune")],ignore_index=True)
    assert h.y.nunique()==2
    y=h.y.to_numpy();ids=h.loan_id.to_numpy();amount=h.loan_amnt.to_numpy()
    rows=[];curves=[];cal=[];caps=[];screens=[];monthly=[];scenarios=[];sens=[];deciles=[];preds={};raw_preds={}
    for m in lock["models"]:
        name=m["model"];print("Evaluating locked",name,flush=True)
        b=joblib.load(priv/(name+".joblib"))
        raw,p=predict_bundle(b,matrix(h,b["protocol"]));preds[name]=p;raw_preds[name]=raw
        result=metric_dict(y,p);rawresult=metric_dict(y,raw)
        rows.append(dict(model=name,protocol=b["protocol"],kind=b["kind"],calibration=b["calibration_method"],**result,raw_ap=rawresult["ap"],raw_brier=rawresult["brier"],raw_log_loss=rawresult["log_loss"]))
        fpr,tpr,_=roc_curve(y,p);prec,rec,_=precision_recall_curve(y,p)
        curves.extend([compact_curve(fpr,tpr,name,"ROC"),compact_curve(rec,prec,name,"PR")])
        # Only sufficiently supported calibration bins are published.
        z=support(reliability(y,p),c);z["model"]=name;cal.append(z)
        for f in c["rank_capture_fractions"]:caps.append(dict(model=name,**top_capture(y,p,ids,f)))
        sc=screen(y,p,b["threshold"],amount);screens.append(dict(model=name,**sc))
        for month,ix in h.groupby(h.issue_date.dt.to_period("M")).indices.items():
            yy=y[ix]
            if len(ix)>=c["minimum_report_group_n"] and min(yy.sum(),len(yy)-yy.sum())>=c["minimum_report_group_events"]:
                monthly.append(dict(model=name,month=str(month),**metric_dict(yy,p[ix])))
        if b["kind"]!="constant":
            flag=p>=b["threshold"]
            for lgd in c["lgd_scenario_values"]:
                scenarios.append(dict(model=name,lgd_assumption=lgd,predicted_weighted_principal_proxy_total=float(np.sum(lgd*p*amount)),
                                      predicted_weighted_principal_proxy_retained=float(np.sum(lgd*p[~flag]*amount[~flag])),
                                      observed_chargeoff_principal_proxy_flagged=float(amount[flag&(y==1)].sum()),retained_loan_n=int((~flag).sum())))
        # Stricter aging: first six holdout months, no re-fit/re-tune.
        early=h.issue_date.lt(pd.Timestamp("2015-01-01")).to_numpy()
        sens.append(dict(model=name,scenario="Earlier holdout, additional six-month age margin",**metric_dict(y[early],p[early])))
        if name in ["A_scorecard","A_boosting","B_boosting"]:
            idx=rank_indices(p,ids)
            for j,group in enumerate(np.array_split(idx,10),1):
                deciles.append(dict(model=name,risk_decile=j,n=len(group),events=int(y[group].sum()),observed=float(y[group].mean()),mean_predicted=float(p[group].mean()),
                                    mean_generic_score=float(points(p[group]).mean())))
    metric_table=pd.DataFrame(rows);metric_table.to_csv(tables/"holdout_metrics.csv",index=False)
    pd.concat(curves,ignore_index=True).to_csv(tables/"holdout_curves.csv",index=False)
    pd.concat(cal,ignore_index=True).to_csv(tables/"holdout_calibration.csv",index=False)
    for name,rs in [("holdout_rank_capture",caps),("holdout_frozen_screen",screens),("monthly_performance",monthly),("scenario_exposure",scenarios),("age_margin_sensitivity",sens),("risk_deciles",deciles)]:
        pd.DataFrame(rs).to_csv(tables/(name+".csv"),index=False)
    drift=[]
    for col in A_NUM+A_CAT:
        v=psi_numeric(train[col],h[col]) if col in A_NUM else psi_category(train[col],h[col])
        drift.append(dict(feature=col,psi=v,train_missing=float(train[col].isna().mean()),holdout_missing=float(h[col].isna().mean())))
    pd.DataFrame(drift).sort_values("psi",ascending=False).to_csv(tables/"feature_drift.csv",index=False)
    # Score PSI based on train-defined score bins (training reference is in-sample).
    score_drift=[]
    for key in ["A_scorecard","A_boosting","B_boosting"]:
        b=joblib.load(priv/(key+".joblib"));_,tp=predict_bundle(b,matrix(train,b["protocol"]))
        score_drift.append(dict(model=key,psi=psi_numeric(pd.Series(tp),pd.Series(preds[key]))))
    pd.DataFrame(score_drift).to_csv(tables/"score_drift.csv",index=False)
    print("Computing paired block-bootstrap uncertainties",flush=True)
    paired=bootstrap_deltas(h,preds,c);paired.to_csv(tables/"paired_bootstrap.csv",index=False)
    summary={"holdout_rows":len(h),"holdout_events":int(y.sum()),"holdout_prevalence":float(y.mean()),"holdout_months":int(h.issue_date.dt.to_period("M").nunique()),
             "model_lock_sha256":sha256(priv/"model_lock.json"),"protocol_sha256":lock["protocol_sha256"],"elapsed_seconds":round(time.monotonic()-start,2),
             "notes":["Retrospective resolved-only outcome; unknown exact observation snapshot.","Metrics on unchanged chronological holdout. Equal-capacity rank metrics are descriptive; frozen thresholds chosen without holdout labels.","Constant baseline ties all observations; its threshold flag rate is not a meaningful capacity policy.","Exposure scenario assumes originating loan amount as principal proxy and illustrative LGD; not expected accounting loss or returns.","Bootstrap has twelve issue-month blocks; interval uncertainty is approximate."],
             "metric_rows":rows}
    dump_json(tables/"evaluation_summary.json",summary)
    dump_json(done,{"model_lock_sha256":summary["model_lock_sha256"],"result_sha256":sha256(tables/"holdout_metrics.csv"),"holdout_rows":len(h),"completed":True})
    print("Holdout evaluation complete",len(h),"rows",flush=True)
