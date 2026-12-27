"""Aggregate EDA, generated after locked evaluation; no case records in outputs."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .common import context,table_dir,load_json
from .models import get_part
from .metrics import wilson
from .evaluate import support

def rates(df,group,c):
    t=df.groupby(group,observed=True,dropna=False).agg(n=("y","size"),events=("y","sum")).reset_index()
    t=t[(t.n>=c["minimum_report_group_n"])&(t.events>=c["minimum_report_group_events"])&((t.n-t.events)>=c["minimum_report_group_events"])].copy()
    t["observed_rate"]=t.events/t.n;t["ci_low"],t["ci_high"]=wilson(t.events,t.n)
    return t
def generate(root):
    root,c=context(root);t=table_dir(root)
    if not (root/"artifacts/private/evaluation_complete.json").exists():raise RuntimeError("Complete locked holdout before EDA output that uses outcomes across full source")
    raw_path=root/"data/processed/accepted_loans_staging.parquet"
    # Use narrow Arrow read for volume, status and exposure overview.
    raw=pq.read_table(raw_path,columns=["issue_date","term_months","loan_status","loan_amnt","funded_amnt"]).to_pandas()
    raw["year"]=pd.to_datetime(raw.issue_date).dt.year
    raw["terminal"]=raw.loan_status.isin(["Fully Paid","Charged Off"])
    raw["charged"]=raw.loan_status.eq("Charged Off")
    ann=raw.groupby(["year","term_months"]).agg(n=("loan_status","size"),requested_or_listed_principal=("loan_amnt","sum"),committed_funding=("funded_amnt","sum"),resolved=("terminal","sum"),charged_off=("charged","sum")).reset_index()
    ann["unresolved_or_other_share"]=1-ann.resolved/ann.n
    ann=ann[ann.n>=c["minimum_report_group_n"]].copy()
    # Do not publish small outcome cells.
    ann.loc[(ann.resolved<100)|(ann.charged_off<10)|((ann.resolved-ann.charged_off)<10),["charged_off"]]=np.nan
    ann.to_csv(t/"source_vintage_term.csv",index=False)
    # Age-proxy comparable cohort by term (descriptive, not model-comparison).
    issue=pd.to_datetime(raw.issue_date);ref=pd.Timestamp(c["latest_observed_origination_month_proxy"])
    cut36=ref-pd.DateOffset(months=42);cut60=ref-pd.DateOffset(months=66)
    elig=((raw.term_months.eq(36)&issue.le(cut36))|(raw.term_months.eq(60)&issue.le(cut60)))&issue.ge(c["cohort_start_inclusive"])
    q=raw[elig&raw.terminal].copy();q["y"]=q.charged.astype(int)
    rates(q,"term_months",c).to_csv(t/"seasoned_term_comparison.csv",index=False)
    # Legacy status sensitivity counts, not used in training.
    eligible=pd.read_parquet(root/"artifacts/private/eligible_audit.parquet")
    status=eligible.loan_status.value_counts()
    canonical=int(status.reindex(["Fully Paid","Charged Off"],fill_value=0).sum())
    pd.DataFrame({"status_group":["canonical_terminal","legacy_or_other"],
      "n":[canonical,int(len(eligible)-canonical)]}).to_csv(t/"eligible_status_summary.csv",index=False)
    del raw,q,eligible
    # Outcomes-based EDA limited to development (train+tune+calibration+policy).
    dev=pd.concat([get_part(root,p) for p in ["train","tune","calibration","policy"]],ignore_index=True)
    dev["income_band"]=pd.cut(np.expm1(dev.log_income),[0,30000,50000,75000,100000,150000,np.inf],right=False).astype("string").fillna("Missing")
    dev["dti_band"]=pd.cut(dev.dti,[0,10,20,30,40,np.inf],right=False).astype("string").fillna("Missing")
    dev["util_band"]=pd.cut(dev.revol_util,[0,25,50,75,100,np.inf],right=False).astype("string").fillna("Missing")
    dev["history_band"]=pd.cut(dev.credit_age_months/12,[0,5,10,15,20,30,np.inf],right=False).astype("string").fillna("Missing")
    dev["fico_band"]=pd.cut(dev.fico_mid,[300,640,660,680,700,720,740,760,780,851],right=False).astype("string").fillna("Missing")
    dev["month"]=dev.issue_date.dt.to_period("M").astype(str)
    for group in ["purpose","home_ownership","income_band","dti_band","util_band","history_band","fico_band","grade","month","emp_years"]:
        rates(dev,group,c).rename(columns={group:"segment"}).to_csv(t/(f"risk_by_{group}.csv"),index=False)
    # Compare principal and funded amounts at source scope using audited staging, distributions aggregated.
    vol=pq.read_table(raw_path,columns=["loan_amnt","funded_amnt","int_rate","installment","issue_date","term_months"]).to_pandas()
    intervals=np.array([0,2500,5000,7500,10000,15000,20000,25000,30000,35000,40000,np.inf])
    d=[]
    for col in ["loan_amnt","funded_amnt"]:
        b=pd.cut(vol[col],intervals,right=False)
        for grp,n in b.value_counts(sort=False).items():
            if n>=c["minimum_report_group_n"]:d.append({"measure":col,"band":str(grp),"n":int(n)})
    pd.DataFrame(d).to_csv(t/"amount_histogram.csv",index=False)
    # Pricing and purpose are observational, not investment returns.
    pricing=dev.groupby("purpose",observed=True,dropna=False).agg(n=("y","size"),events=("y","sum"),mean_nominal_rate=("interest_rate","mean"),median_amount=("loan_amnt","median"),mean_dti=("dti","mean")).reset_index()
    pricing=support(pricing,c);pricing["observed_rate"]=pricing.events/pricing.n
    pricing.to_csv(t/"purpose_pricing.csv",index=False)
    selected=["log_income","dti","emp_years","credit_age_months","delinq_2yrs","inq_last_6mths","open_acc","log_revol_bal","revol_util","fico_mid","interest_rate","loan_to_income"]
    dev["year"]=dev.issue_date.dt.year
    dev.groupby("year")[selected].agg(lambda x:x.isna().mean()).to_csv(t/"missingness_by_year.csv")
    # Grouped distribution/association summaries, not case-level data.
    dist=[]
    for col in selected:
        for y,g in dev.groupby("y"):
            values=g[col].dropna();qs=values.quantile([.05,.25,.5,.75,.95])
            if len(values)>=100:
                dist.append(dict(feature=col,outcome=int(y),n=len(values),q05=qs.loc[.05],q25=qs.loc[.25],median=qs.loc[.5],q75=qs.loc[.75],q95=qs.loc[.95]))
    pd.DataFrame(dist).to_csv(t/"development_distribution_quantiles.csv",index=False)
    print("EDA aggregate tables generated",flush=True)
