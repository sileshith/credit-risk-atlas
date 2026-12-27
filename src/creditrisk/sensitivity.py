"""Development-only methodological sensitivity; no holdout read or re-tune."""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from .common import context,table_dir
from .models import get_part,prep
from .features import matrix,A_NUM,A_CAT
from .metrics import metric_dict

def run(root):
    root,c=context(root);seed=c["seed"]
    train=get_part(root,"train");tune=get_part(root,"tune")
    combos=[("temporal_unweighted",train,tune,A_NUM,A_CAT,None),
            ("temporal_weighted",train,tune,A_NUM,A_CAT,"balanced"),
            ("temporal_no_redundant_ratio",train,tune,[x for x in A_NUM if x!="open_to_total_ratio"],A_CAT,None),
            ("temporal_no_emp_years",train,tune,[x for x in A_NUM if x!="emp_years"],A_CAT,None)]
    pool=pd.concat([train,tune],ignore_index=True)
    f,e=train_test_split(pool,test_size=len(tune),random_state=seed,stratify=pool.y)
    combos.append(("random_development_split",f,e,A_NUM,A_CAT,None))
    rows=[]
    for name,fit,ev,num,cat,weight in combos:
        model=Pipeline([("prep",prep(num,cat)),("model",LogisticRegression(C=1.0,max_iter=400,class_weight=weight))])
        model.fit(matrix(fit,"A"),fit.y)
        pp=model.predict_proba(matrix(ev,"A"))[:,1]
        rows.append(dict(scenario=name,train_rows=len(fit),**metric_dict(ev.y,pp)))
    pd.DataFrame(rows).to_csv(table_dir(root)/"development_sensitivity.csv",index=False)
