"""Independent synthetic checks; never access the real row-level dataset."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from creditrisk.features import engineer,matrix,feature_names,assert_feature_matrix,RAW_APPROVED,FORBIDDEN
from creditrisk.cohort import partition_dates,assert_partition_integrity
from creditrisk.scorecard import WoeScorecard,points
from creditrisk.metrics import metric_dict,screen,top_capture,wilson
from creditrisk.evaluate import psi_numeric,psi_category
from creditrisk.models import make_model,predict_raw,calibrator_fit,calibrate

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/"configs/research_protocol.json").read_text())

def sample(n=240):
    rng=np.random.default_rng(12)
    d={c: np.ones(n)*5 for c in RAW_APPROVED}
    d.update(annual_inc=rng.uniform(20000,120000,n),dti=rng.uniform(1,38,n),emp_length=["< 1 year"]*n,
             earliest_credit_line_date=pd.to_datetime(["2000-01-01"]*n),issue_date=pd.to_datetime(["2010-01-01"]*n),
             open_acc=rng.integers(1,12,n),total_acc=np.full(n,15),
             revol_bal=rng.uniform(100,10000,n),revol_util=rng.uniform(0,100,n),
             home_ownership=["RENT"]*n,purpose=["credit_card"]*n,fico_range_low=np.full(n,660),fico_range_high=np.full(n,664),
             int_rate=np.full(n,12.),loan_amnt=np.full(n,5000.),installment=np.full(n,200.),
             grade=["B"]*n,verification_status=["Verified"]*n)
    raw=pd.DataFrame(d);y=(raw.dti>20).astype(int)
    return raw,y

def test_feature_schema_and_row_local_invalid_domains():
    raw,_=sample(5)
    raw.loc[0,"annual_inc"]=0
    raw.loc[1,"total_acc"]=0
    raw.loc[2,"open_acc"]=100
    raw.loc[3,"earliest_credit_line_date"]=pd.Timestamp("2011-01-01")
    raw.loc[4,"fico_range_low"]=950
    X=engineer(raw)
    assert np.isnan(X.loc[0,"loan_to_income"])
    assert X.loc[[1,2],"open_to_total_ratio"].isna().all()
    assert np.isnan(X.loc[3,"credit_age_months"])
    assert np.isnan(X.loc[4,"fico_mid"])
    assert X.emp_years.eq(0).all()
    assert list(X.columns)==feature_names("B")
    assert set(matrix(X,"A")).isdisjoint(FORBIDDEN)
    with pytest.raises(ValueError):assert_feature_matrix(matrix(X,"A").assign(y=0),"A")

def test_chronology_boundaries():
    x=pd.Series(pd.to_datetime(["2012-12-01","2013-01-01","2013-07-01","2014-01-01","2014-07-01","2015-06-01"]))
    assert partition_dates(x,CONFIG).tolist()==["train","tune","calibration","policy","holdout","holdout"]

def test_woe_monotone_and_points():
    raw,y=sample()
    X=engineer(raw)
    X=matrix(X,"A")
    from creditrisk.features import A_NUM,A_CAT
    model=WoeScorecard(A_NUM,A_CAT).fit(X,y)
    dt=X.dti.to_numpy();cuts=model.spec["dti"]["cuts"]
    idx=np.searchsorted(cuts,dt,side="right")
    rates=[float(y[idx==i].mean()) for i in range(len(cuts)+1)]
    assert np.all(np.diff(rates)>=-1e-12)
    assert np.isclose(points([1/51])[0],600)
    assert np.isclose(points([1/101])[0],620)
    offset,bins=model.bin_table()
    W=model.transform(X)
    computed=offset-(20/np.log(2))*W.to_numpy()@model.model.coef_[0]
    assert np.allclose(computed,points(model.predict_proba(X)[:,1]))

def test_metrics_known_and_zero_denominator():
    y=[0,0,1,1];p=[.1,.2,.8,.9]
    d=metric_dict(y,p);assert d["ap"]==d["roc_auc"]==1
    assert d["gini"]==d["ks"]==1
    assert metric_dict(y,[.5]*4)["ap"]==.5
    assert screen(y,[.5]*4,.5)["retained_observed_chargeoff_rate"] is None
    assert top_capture(y,p,[1,2,3,4],.5)["capture"]==1
    lo,hi=wilson(np.array([50]),np.array([100]));assert lo[0]<.5<hi[0]

def test_drift_and_deterministic_calibration():
    raw,y=sample()
    X=matrix(engineer(raw),"A")
    model=make_model("logistic","A",{"C":.1})
    model.fit(X.iloc[:160],y.iloc[:160])
    p=predict_raw(model,X.iloc[160:200])
    cal=calibrator_fit("sigmoid",p,y.iloc[160:200])
    h=calibrate("sigmoid",cal,predict_raw(model,X.iloc[200:]))
    assert np.isfinite(h).all() and np.all((h>0)&(h<1))
    assert psi_numeric(X.dti,X.dti)==0
    assert psi_category(X.purpose,X.purpose)==0
