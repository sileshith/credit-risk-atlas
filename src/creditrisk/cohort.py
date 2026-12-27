from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from .common import context,sha256,dump_json,load_json
from .features import engineer,RAW_APPROVED

PARTS=["train","tune","calibration","policy","holdout"]

def partition_dates(s,c):
    s=pd.to_datetime(s)
    edges=[c["cohort_start_inclusive"],c["train_end_exclusive"],c["tune_end_exclusive"],c["calibration_end_exclusive"],c["policy_end_exclusive"],c["holdout_end_exclusive"]]
    return pd.cut(s,bins=pd.to_datetime(edges),labels=PARTS,right=False)

def cohort_mask(df,c):
    issue=pd.to_datetime(df.issue_date)
    return (df.term_months.eq(c["primary_term_months"]) & issue.ge(c["cohort_start_inclusive"]) &
            issue.lt(c["cohort_end_exclusive"]))

def assert_partition_integrity(frames):
    seen=set(); last=None
    for name in PARTS:
        df=frames[name]
        if len(df)==0 or df.loan_id.duplicated().any(): raise ValueError(f"Invalid partition: {name}")
        ids=set(df.loan_id)
        if seen.intersection(ids): raise ValueError("Duplicate IDs across partitions")
        seen.update(ids)
        d=pd.to_datetime(df.issue_date)
        if last is not None and not last<d.min(): raise ValueError("Nonchronological partition")
        last=d.max()

def prepare(root):
    root,c=context(root); source=root/"data/processed/accepted_loans_staging.parquet"
    if sha256(source)!=c["staging_sha256"]: raise RuntimeError("Staging data checksum mismatch")
    a=load_json(root/"reports/audit/staging_manifest.json")
    if a["source_sha256"]!=c["source_sha256"]: raise RuntimeError("Raw provenance mismatch")
    end=pd.Timestamp(c["latest_observed_origination_month_proxy"])-pd.DateOffset(months=c["primary_term_months"]+c["proxy_grace_months"])
    assert pd.Timestamp(c["cohort_end_exclusive"])-pd.DateOffset(months=1)<=end
    # Stage data is filtered in Arrow; partition boundaries are predetermined.
    cols=list(dict.fromkeys(["loan_id","issue_date","term_months","loan_status","resolved_chargeoff_candidate","loan_amnt","funded_amnt","annual_inc","int_rate","grade","fico_range_low","fico_range_high",*RAW_APPROVED]))
    filters=[("term_months","=",c["primary_term_months"]),("issue_date",">=",pd.Timestamp(c["cohort_start_inclusive"]).date()),("issue_date","<",pd.Timestamp(c["cohort_end_exclusive"]).date())]
    raw=pq.read_table(source,columns=cols,filters=filters).to_pandas()
    if not cohort_mask(raw,c).all(): raise RuntimeError("Cohort filter contradiction")
    raw["issue_date"]=pd.to_datetime(raw.issue_date)
    raw["partition"]=partition_dates(raw.issue_date,c)
    if raw.partition.isna().any(): raise ValueError("Unassigned cohort rows")
    # Retain all eligible rows for post-lock attrition audit, without exporting outcomes.
    eligible_dir=root/"artifacts/private";eligible_dir.mkdir(parents=True,exist_ok=True)
    raw[["loan_id","issue_date","term_months","loan_status","partition","loan_amnt"]].to_parquet(eligible_dir/"eligible_audit.parquet",index=False)
    resolved=raw[raw.loan_status.isin([c["target_positive"],c["target_negative"]])].copy()
    resolved["y"]=resolved.loan_status.eq(c["target_positive"]).astype("int8")
    if not resolved.y.eq(resolved.resolved_chargeoff_candidate).all(): raise RuntimeError("Label mismatch")
    X=engineer(resolved)
    staging=pd.concat([resolved[["loan_id","issue_date","term_months","loan_amnt","y","partition"]],X],axis=1).sort_values(["issue_date","loan_id"])
    frames={k:staging[staging.partition.eq(k)].copy() for k in PARTS}
    assert_partition_integrity(frames)
    priv=root/"data/processed/splits";priv.mkdir(parents=True,exist_ok=True)
    manifest={"protocol_version":c["version"],"protocol_sha256":sha256(root/"configs/research_protocol.json"),"staging_sha256":c["staging_sha256"],
              "source_rows":a["retained_loan_rows"],"eligible_before_status_filter":len(raw),"resolved_rows":len(staging),
              "excluded_status_or_legacy":len(raw)-len(staging),"excluded_outside_term_or_age":a["retained_loan_rows"]-len(raw),
              "warning":"Older-vintage age proxy only. No verified observation cutoff or historical event availability. Test outcomes withheld from pre-lock manifest.",
              "splits":{}}
    for k,df in frames.items():
        path=priv/(k+".parquet")
        if path.exists(): raise FileExistsError("Existing split; use a fresh copy or explicit archived run")
        df.to_parquet(path,index=False,compression="zstd")
        rec={"rows":len(df),"first_issue_month":df.issue_date.min().strftime("%Y-%m"),"last_issue_month":df.issue_date.max().strftime("%Y-%m"),"private_split_sha256":sha256(path)}
        if k!="holdout":
            rec.update(events=int(df.y.sum()),prevalence=float(df.y.mean()))
            if df.y.nunique()!=2: raise ValueError(f"Insufficient event support: {k}")
        manifest["splits"][k]=rec
    dump_json(root/"artifacts/private/split_manifest.json",manifest)
    # Only aggregate split counts and dates. No row-linked IDs.
    public={**manifest,"splits":{k:{x:y for x,y in v.items() if x!="private_split_sha256"} for k,v in manifest["splits"].items()}}
    dump_json(root/"reports/public/tables/split_design.json",public)
    print("Prepared chronological partitions (holdout outcomes not reported):")
    for k,v in manifest["splits"].items(): print(k, v["rows"], v["first_issue_month"],v["last_issue_month"])
