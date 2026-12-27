"""Training-only WOE binning and additive logistic scorecard."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Monotonicity choices are set before model fitting, not selected on holdout.
MONOTONE_BAD_RATE={"dti":1,"revol_util":1,"credit_age_months":-1,"log_income":-1,"fico_mid":-1}

def monotone_cuts(x,y,cuts,direction):
    """Pool adjacent empirical bad-rate violations, excluding missing."""
    ix=np.searchsorted(cuts,x,side="right")
    pools=[]
    for k in range(len(cuts)+1):
        mask=ix==k
        n=int(mask.sum()); bad=int(y[mask].sum())
        pools.append([k,k,n,bad])
        while len(pools)>1:
            a,b=pools[-2],pools[-1]
            ra=a[3]/max(a[2],1);rb=b[3]/max(b[2],1)
            if a[2]==0 or b[2]==0 or direction*(rb-ra)<0:
                pools[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
            else: break
    return np.array([cuts[p[1]] for p in pools[:-1]],dtype=float)

class WoeScorecard:
    def __init__(self, numeric, categorical, C=1.0, bins=5, min_category=100, smooth=.5):
        self.numeric=list(numeric);self.categorical=list(categorical);self.C=C
        self.bins=bins;self.min_category=min_category;self.smooth=smooth

    @staticmethod
    def _num(x,cuts):
        a=pd.to_numeric(x,errors="coerce").to_numpy(dtype=float,na_value=np.nan)
        ans=np.full(len(a),"MISSING",dtype=object);ok=np.isfinite(a)
        ans[ok]=np.searchsorted(cuts,a[ok],side="right").astype(str)
        return pd.Series(ans,index=x.index)

    @staticmethod
    def _cat(x,known):
        s=x.fillna("MISSING").astype(str)
        return s.where(s.isin(known),"OTHER")

    def fit(self,X,y):
        y=np.asarray(y,dtype=int)
        self.columns=list(X.columns);self.spec={};self.details=[]
        for col in self.columns:
            x=X[col]
            if col in self.numeric:
                a=pd.to_numeric(x,errors="coerce").to_numpy(dtype=float,na_value=np.nan);valid=np.isfinite(a)
                cuts=np.unique(np.quantile(a[valid],np.linspace(0,1,self.bins+1)[1:-1])) if valid.any() else np.array([])
                if valid.any(): cuts=cuts[(cuts>a[valid].min()) & (cuts<a[valid].max())]
                if col in MONOTONE_BAD_RATE and len(cuts):
                    cuts=monotone_cuts(a[valid],y[valid],cuts,MONOTONE_BAD_RATE[col])
                labels=self._num(x,cuts);spec={"kind":"numeric","cuts":cuts}
            else:
                s=x.fillna("MISSING").astype(str);known=set(s.value_counts()[lambda v:v>=self.min_category].index)
                labels=self._cat(x,known);spec={"kind":"categorical","known":known}
            stats=pd.DataFrame({"bin":labels.to_numpy(),"y":y}).groupby("bin",sort=True).y.agg(["count","sum"])
            B=float(y.sum());G=float(len(y)-B);k=len(stats)
            stats["good"]=stats["count"]-stats["sum"]
            stats["bad_share"]=(stats["sum"]+self.smooth)/(B+self.smooth*k)
            stats["good_share"]=(stats["good"]+self.smooth)/(G+self.smooth*k)
            stats["woe"]=np.log(stats.good_share/stats.bad_share)
            stats["iv_component"]=(stats.good_share-stats.bad_share)*stats.woe
            spec["map"]=stats.woe.to_dict();self.spec[col]=spec
            for b,r in stats.iterrows():
                if spec["kind"]=="numeric" and b!="MISSING":
                    j=int(b);edges=[-np.inf,*spec["cuts"],np.inf]
                    name=f"[{edges[j]:.6g}, {edges[j+1]:.6g})"
                else: name=str(b)
                self.details.append(dict(feature=col,bin=name,n=int(r["count"]),events=int(r["sum"]),woe=float(r.woe),iv_component=float(r.iv_component)))
        self.model=LogisticRegression(C=self.C,max_iter=500,solver="lbfgs")
        self.model.fit(self.transform(X),y)
        return self

    def transform(self,X):
        if list(X.columns)!=self.columns: raise ValueError("Scorecard feature mismatch")
        result={}
        for col,spec in self.spec.items():
            labels=self._num(X[col],spec["cuts"]) if spec["kind"]=="numeric" else self._cat(X[col],spec["known"])
            result[col]=labels.map(spec["map"]).fillna(0.0).to_numpy()
        return pd.DataFrame(result,index=X.index)

    def predict_proba(self,X): return self.model.predict_proba(self.transform(X))

    def bin_table(self,base_points=600,base_odds=50,pdo=20):
        factor=pdo/np.log(2); coeff=dict(zip(self.columns,self.model.coef_[0]))
        offset=base_points-factor*np.log(base_odds)-factor*self.model.intercept_[0]
        out=pd.DataFrame(self.details)
        out["coefficient"]=out.feature.map(coeff)
        out["points_contribution"]=-factor*out.coefficient*out.woe
        return offset,out

def points(p,base=600,odds=50,pdo=20):
    p=np.clip(np.asarray(p),1e-9,1-1e-9)
    return base+(pdo/np.log(2))*(np.log((1-p)/p)-np.log(odds))
