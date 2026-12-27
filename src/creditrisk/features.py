from __future__ import annotations
import numpy as np
import pandas as pd

# Conservative candidate features based on corroborating published historical
# dictionary descriptions. Precise per-row historical field availability cannot
# be independently established without original as-of snapshots.
A_NUM = ["log_income","dti","emp_years","credit_age_months","delinq_2yrs",
         "inq_last_6mths","open_acc","pub_rec","log_revol_bal","revol_util",
         "total_acc","open_to_total_ratio"]
A_CAT = ["home_ownership","purpose"]
B_NUM = A_NUM + ["fico_mid","interest_rate","log_loan_amount","loan_to_income","installment_to_monthly_income"]
B_CAT = A_CAT + ["grade","verification_status"]
METADATA = ["loan_id","issue_date","term_months","loan_status","resolved_chargeoff_candidate","loan_amnt"]
RAW_APPROVED = ["annual_inc","dti","emp_length","earliest_credit_line_date","issue_date","delinq_2yrs",
                "inq_last_6mths","open_acc","pub_rec","revol_bal","revol_util","total_acc","home_ownership","purpose",
                "fico_range_low","fico_range_high","int_rate","loan_amnt","installment","grade","verification_status"]
FORBIDDEN = {"loan_id","loan_status","resolved_chargeoff_candidate","issue_date","term_months","y","partition",
             "funded_amnt","member_id","last_pymnt_d","total_pymnt","recoveries","last_fico_range_low","pymnt_plan",
             "earliest_credit_line_date","addr_state","zip_code"}

def feature_names(protocol):
    if protocol=="A": return A_NUM + A_CAT
    if protocol=="B": return B_NUM + B_CAT
    raise ValueError("Unknown protocol")

def assert_feature_matrix(X, protocol):
    expected=feature_names(protocol)
    if list(X.columns)!=expected or FORBIDDEN.intersection(X.columns):
        raise ValueError("Feature registry violation: unexpected, forbidden or out-of-order features")

def nonnegative(s):
    s=pd.to_numeric(s,errors="coerce")
    return s.where(np.isfinite(s)&(s>=0))

def positive(s): return nonnegative(s).where(lambda a:a>0)
def ratio(num,den):
    return nonnegative(num)/positive(den)

def category(s):
    # Python objects with np.nan, portable across sklearn versions.
    return s.astype("object").where(pd.notna(s),np.nan)

def engineer(raw):
    missing=set(RAW_APPROVED)-set(raw.columns)
    if missing: raise ValueError(f"Required input features missing: {sorted(missing)}")
    X=pd.DataFrame(index=raw.index)
    X["log_income"]=np.log1p(positive(raw.annual_inc))
    X["dti"]=nonnegative(raw.dti)
    e=raw.emp_length.astype("string")
    X["emp_years"]=pd.to_numeric(e.str.extract(r"(\d+)",expand=False),errors="coerce").astype(float)
    X.loc[e.str.contains("<",regex=False,na=False),"emp_years"]=0.0
    X["emp_years"]=X["emp_years"].where(X["emp_years"].between(0,10))
    orig=pd.to_datetime(raw.issue_date)
    first=pd.to_datetime(raw.earliest_credit_line_date)
    age=(orig.dt.year-first.dt.year)*12+(orig.dt.month-first.dt.month)
    X["credit_age_months"]=nonnegative(age)
    for col in ["delinq_2yrs","inq_last_6mths","open_acc","pub_rec","revol_util","total_acc"]:
        X[col]=nonnegative(raw[col])
    X["log_revol_bal"]=np.log1p(nonnegative(raw.revol_bal))
    X["open_to_total_ratio"]=ratio(raw.open_acc,raw.total_acc).where(lambda s:s<=1)
    X["home_ownership"]=category(raw.home_ownership)
    X["purpose"]=category(raw.purpose)
    fico=(pd.to_numeric(raw.fico_range_low,errors="coerce")+pd.to_numeric(raw.fico_range_high,errors="coerce"))/2
    X["fico_mid"]=fico.where(fico.between(300,850)&(raw.fico_range_low<=raw.fico_range_high))
    X["interest_rate"]=nonnegative(raw.int_rate)
    X["log_loan_amount"]=np.log1p(positive(raw.loan_amnt))
    X["loan_to_income"]=ratio(raw.loan_amnt,raw.annual_inc)
    X["installment_to_monthly_income"]=ratio(raw.installment,raw.annual_inc/12.0)
    X["grade"]=category(raw.grade)
    X["verification_status"]=category(raw.verification_status)
    return X[feature_names("B")]

def matrix(df,protocol):
    X=df.loc[:,feature_names(protocol)]
    assert_feature_matrix(X,protocol)
    return X
