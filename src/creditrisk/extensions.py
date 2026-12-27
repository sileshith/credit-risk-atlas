"""Post-lock diagnostics and development-only benchmark extensions.

Never refit or select an original locked model from holdout results.
All exported tables contain aggregate statistics only.
"""
from __future__ import annotations
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, f1_score, balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
from .common import context,load_json,sha256,table_dir,dump_json
from .features import A_NUM,A_CAT,matrix
from .models import get_part,make_model,prep,predict_raw,predict_bundle,logit
from .metrics import metric_dict,screen,reliability,wilson
from .cli import verify

# Broad geography for descriptive monitoring only, never a feature.
# Five groups follow the benchmark-inspired categorization supplied by the user.
REGION = {s:r for r,states in {
    "West":"CA OR UT WA CO NV AK MT HI WY ID",
    "Southwest":"AZ TX NM OK",
    "Southeast":"GA NC VA FL KY SC LA AL WV DC AR TN MS",
    "Midwest":"IL MO MN OH WI KS MI SD IA NE IN ND",
    "Northeast":"CT NY PA NJ RI MA MD VT NH ME DE"}.items() for s in states.split()}
MONOTONE = {"log_income":-1,"credit_age_months":-1,"dti":1,"revol_util":1,
            "inq_last_6mths":1,"delinq_2yrs":1,"pub_rec":1}
COMPOSITE_BAD = {"Charged Off","Default","Does not meet the credit policy. Status:Charged Off",
                 "In Grace Period","Late (16-30 days)","Late (31-120 days)"}

def income_band(log_income):
    income=np.expm1(log_income)
    # Compare using log boundaries to avoid roundtrip floating-point at exact cutpoints.
    return pd.cut(log_income,[-np.inf,np.log1p(100000),np.log1p(200000),np.inf],
                  labels=["≤ $100k","$100k–$200k","> $200k"],include_lowest=True).astype("string").fillna("Missing")

def threshold_metrics(y,p,threshold):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float); flag=p>=threshold
    s=screen(y,p,threshold)
    return {**s,"f1":float(f1_score(y,flag,zero_division=0)),
            "balanced_accuracy":float(balanced_accuracy_score(y,flag)),
            "mcc":float(matthews_corrcoef(y,flag)),
            "npv": float(s["tn"]/(s["tn"]+s["fn"])) if s["tn"]+s["fn"] else None}

def expected_calibration_error(y,p):
    r=reliability(y,p,10)
    return float((r.n*(r.observed-r.predicted).abs()).sum()/r.n.sum())

def calibration_diagnostics(y,p,baseline_brier):
    p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=int)
    m=metric_dict(y,p)
    # Diagnostic regression on evaluated outcomes, never applied to recalibrate predictions.
    intercept=slope=None
    if np.ptp(p)>1e-10:
        lr=LogisticRegression(penalty=None,max_iter=1000,tol=1e-9)
        lr.fit(logit(p).reshape(-1,1),y)
        intercept=float(lr.intercept_[0]);slope=float(lr.coef_[0,0])
    return {"ece_10_uniform":expected_calibration_error(y,p),"diagnostic_calibration_intercept":intercept,
            "diagnostic_calibration_slope":slope,"brier_skill_vs_frozen_constant":float(1-m["brier"]/baseline_brier)}

def supported(t,c):
    return t[(t.n>=max(200,c["minimum_report_group_n"]))&(t.events>=c["minimum_report_group_events"])&
             (t.n-t.events>=c["minimum_report_group_events"])].copy()

def add_rates(t):
    t["observed_rate"]=t.events/t.n
    t["ci_low"],t["ci_high"]=wilson(t.events,t.n)
    return t

def segment_summaries(dev,c,tables):
    d=dev.assign(income_band=income_band(dev.log_income))
    summary=d.groupby(["purpose","income_band"],observed=True,dropna=False).agg(
        n=("y","size"),events=("y","sum"),mean_nominal_rate=("interest_rate","mean"),
        median_amount=("loan_amnt","median")).reset_index()
    add_rates(supported(summary,c)).to_csv(tables/"income_purpose_risk.csv",index=False)
    g=d.assign(charged_off_principal=np.where(d.y.eq(1),d.loan_amnt,0)).groupby("grade",dropna=False).agg(
        n=("y","size"),events=("y","sum"),originated_principal=("loan_amnt","sum"),
        chargeoff_originated_principal=("charged_off_principal","sum"),mean_nominal_rate=("interest_rate","mean")).reset_index()
    g=add_rates(supported(g,c));g["chargeoff_principal_share"]=g.chargeoff_originated_principal/g.originated_principal
    g.to_csv(tables/"grade_risk_exposure.csv",index=False)

def label_comparison(root,c,tables):
    d=pq.read_table(root/"data/processed/accepted_loans_staging.parquet",columns=["issue_date","term_months","loan_status"]).to_pandas()
    d=d[d.term_months.eq(36)].copy();d["year"]=pd.to_datetime(d.issue_date).dt.year
    d["resolved"]=d.loan_status.isin([c["target_positive"],c["target_negative"]])
    d["event"]=d.loan_status.eq(c["target_positive"]);d["composite"]=d.loan_status.isin(COMPOSITE_BAD)
    g=d.groupby("year").agg(n=("loan_status","size"),resolved=("resolved","sum"),events=("event","sum"),composite_bad=("composite","sum")).reset_index()
    g=g[(g.n>=200)&(g.resolved>=200)&(g.events>=10)&(g.resolved-g.events>=10)&(g.composite_bad>=10)&(g.n-g.composite_bad>=10)].copy()
    g["unresolved_share"]=1-g.resolved/g.n
    g["composite_bad_rate"]=g.composite_bad/g.n
    g["resolved_chargeoff_rate"]=g.events/g.resolved
    g.to_csv(tables/"vintage_label_comparison.csv",index=False)

def region_monitor(source,dev,c,tables):
    source=Path(source).expanduser()
    if sha256(source)!=c["source_sha256"]:raise RuntimeError("Raw source hash mismatch for geography")
    acc=[]
    # Read only five columns, never identifiers, names, zip codes or narratives.
    for ch in pd.read_csv(source,usecols=["issue_d","term","loan_status","addr_state","loan_amnt"],
                          chunksize=200000,dtype={"issue_d":"string","term":"string","loan_status":"string","addr_state":"string"},low_memory=False):
        date=pd.to_datetime(ch.issue_d,format="%b-%Y",errors="coerce")
        ok=(date>=pd.Timestamp(c["cohort_start_inclusive"]))&(date<pd.Timestamp(c["policy_end_exclusive"]))&ch.term.str.strip().eq("36 months")&ch.loan_status.isin([c["target_positive"],c["target_negative"]])
        z=ch.loc[ok,["loan_status","addr_state","loan_amnt"]].copy()
        z["region"]=z.addr_state.map(REGION).fillna("Unknown")
        z["y"]=z.loan_status.eq(c["target_positive"]).astype(int);z["loan_amnt"]=pd.to_numeric(z.loan_amnt,errors="coerce")
        acc.append(z.groupby("region").agg(n=("y","size"),events=("y","sum"),originated_principal=("loan_amnt","sum")).reset_index())
    g=pd.concat(acc).groupby("region",as_index=False).sum(numeric_only=True)
    if int(g.n.sum())!=len(dev) or int(g.events.sum())!=int(dev.y.sum()):raise RuntimeError("Region/dev counts do not reconcile")
    add_rates(supported(g,c)).to_csv(tables/"region_monitoring.csv",index=False)

def developmental_challengers(root,c,tables,lock):
    # Train and tune <= June 2013; assess raw probabilities on Jan–Jun 2014.
    # This is a post-hoc exploratory window already used for the original policy,
    # not fresh untouched validation. No challenger is evaluated on holdout.
    fit=pd.concat([get_part(root,k) for k in ["train","tune"]],ignore_index=True)
    val=get_part(root,"policy"); X=matrix(fit,"A"); V=matrix(val,"A");y=fit.y.to_numpy();vy=val.y.to_numpy()
    baseline=np.full(len(val),y.mean());rows=[]
    def row(name,p,status="completed",detail=""):
        rows.append({"model":name,**metric_dict(vy,p),**{k:v for k,v in threshold_metrics(vy,p,.5).items() if k in ["accuracy","f1","balanced_accuracy","mcc"]},
                     "fit_n":len(fit),"status":status,"detail":detail})
    row("Constant",baseline)
    param=next(m["parameters"] for m in lock["models"] if m["model"]=="A_boosting")
    pfit=prep(A_NUM,A_CAT); XF=pfit.fit_transform(X); VV=pfit.transform(V)
    names=pfit.get_feature_names_out()
    constraints=[MONOTONE.get(n.removeprefix("num__"),0) if n.startswith("num__") else 0 for n in names]
    assert sum(v!=0 for v in constraints)==len(MONOTONE)
    dump_json(tables/"monotonic_constraint_spec.json",{"constraints":{n:int(v) for n,v in zip(names,constraints) if v},
        "note":"Only original numeric columns are constrained. Missingness indicators and one-hot categories are unconstrained. Monotonicity in selected transformed coordinates, not a causal effect."})
    for label,mono in [("LightGBM matched unconstrained",[0]*len(names)),("LightGBM monotonic",constraints)]:
        gb=LGBMClassifier(objective="binary",n_estimators=200,learning_rate=.04,verbosity=-1,n_jobs=2,deterministic=True,
                          force_col_wise=True,random_state=c["seed"],monotone_constraints=mono,**param)
        gb.fit(XF,y);row(label,gb.predict_proba(VV)[:,1],detail="Matched fixed original A booster configuration; raw probability")
    # Matched income ablation using the same logistic hyperparameter and other features.
    lp=next(m["parameters"] for m in lock["models"] if m["model"]=="A_logistic")
    for band in [False,True]:
        xx=X.copy();vv=V.copy();num=A_NUM.copy();cat=A_CAT.copy()
        if band:
            xx["income_band"]=income_band(xx.pop("log_income")).astype(object)
            vv["income_band"]=income_band(vv.pop("log_income")).astype(object)
            num.remove("log_income");cat.append("income_band")
        est=Pipeline([("preprocess",prep(num,cat)),("model",LogisticRegression(solver="lbfgs",max_iter=400,**lp))])
        est.fit(xx,y);row("Logistic, income bands" if band else "Logistic, continuous income",predict_raw(est,vv),detail="Matched features except income representation")
    # The AI-assisted critique suggested two 66-unit layers. This is not exact original v68 TensorFlow code.
    mlp=MLPClassifier(hidden_layer_sizes=(66,66),learning_rate_init=.01,batch_size=250,max_iter=10,
                     alpha=0,random_state=c["seed"],early_stopping=False)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always",ConvergenceWarning)
        mlp.fit(XF,y)
        nonconverged=any(issubclass(w.category,ConvergenceWarning) for w in ws)
    row("MLP 66×66, fixed 10 epochs",mlp.predict_proba(VV)[:,1],
        "iteration_limit" if nonconverged else "completed",
        "Capacity suggested in AI-assisted critique; fixed 10 epochs, no tuning; nonconvergence reported when present")
    pd.DataFrame(rows).to_csv(tables/"development_challengers.csv",index=False)

def run(root,source=None):
    root,c=context(root);tables=table_dir(root);priv=root/"artifacts/private"
    verify(root)
    lock=load_json(priv/"model_lock.json")
    h=get_part(root,"holdout");y=h.y.to_numpy()
    base=pd.read_csv(tables/"holdout_metrics.csv").set_index("model")
    frozen=pd.read_csv(tables/"holdout_frozen_screen.csv").set_index("model")
    rows=[];calrows=[];groups=[]
    for m in lock["models"]:
        name=m["model"];b=joblib.load(priv/(name+".joblib"))
        _,p=predict_bundle(b,matrix(h,b["protocol"]))
        result=metric_dict(y,p)
        for metric in ["ap","roc_auc","brier","log_loss"]:
            if not np.isclose(result[metric],base.loc[name,metric],rtol=1e-10,atol=1e-12):raise RuntimeError(f"Locked metric mismatch: {name}/{metric}")
        for rule,threshold in [("fixed_0.5",.5),("frozen_policy",b["threshold"])]:
            row=threshold_metrics(y,p,threshold)
            if rule=="frozen_policy":
                for k in ["tp","fp","tn","fn"]:
                    if row[k]!=frozen.loc[name,k]:raise RuntimeError("Frozen confusion matrix mismatch")
            rows.append({"model":name,"rule":rule,**row})
        calrows.append({"model":name,**calibration_diagnostics(y,p,float(base.loc["A_constant","brier"]))})
        if name in ["A_scorecard","A_boosting","B_boosting"]:
            g=income_band(h.log_income)
            for key in sorted(g.unique()):
                mask=g.eq(key).to_numpy(dtype=bool); yy=y[mask]
                if len(yy)>=200 and min(yy.sum(),len(yy)-yy.sum())>=10:
                    sc=threshold_metrics(yy,p[mask],b["threshold"])
                    groups.append({"model":name,"income_band":key,**metric_dict(yy,p[mask]),
                                   "flagged_share":sc["flagged_share"],"recall":sc["recall"],"fpr":sc["fpr"]})
    pd.DataFrame(rows).to_csv(tables/"extended_threshold_metrics.csv",index=False)
    pd.DataFrame(calrows).to_csv(tables/"calibration_diagnostics.csv",index=False)
    pd.DataFrame(groups).to_csv(tables/"income_monitoring_holdout.csv",index=False)
    dev=pd.concat([get_part(root,k) for k in ["train","tune","calibration","policy"]],ignore_index=True)
    segment_summaries(dev,c,tables);label_comparison(root,c,tables)
    if source:region_monitor(source,dev,c,tables)
    developmental_challengers(root,c,tables,lock)
    dump_json(tables/"extension_validation.json",{"original_model_count":len(lock["models"]),"holdout_rows":len(h),
        "primary_metrics_matched":True,"frozen_confusion_counts_matched":True,
        "challenger_scope":"train+tune fit, raw probabilities on already-used policy window; no holdout challenger scoring",
        "region_scope":"development only, five benchmark-inspired groups, no geographic inputs" if source else "not run",
        "min_segment_n":200,"min_segment_events_and_nonevents":10})
    print("Post-lock diagnostics and development-only challengers completed")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--source",type=Path)
    a=p.parse_args()
    run(a.root,a.source)
