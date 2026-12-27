from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score,brier_score_loss
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier
from .common import context,load_json,dump_json,sha256,table_dir
from .features import feature_names,matrix,A_NUM,A_CAT,B_NUM,B_CAT
from .scorecard import WoeScorecard
from .metrics import probs,metric_dict

def prep(numeric,categorical):
    trans=[]
    if numeric: trans.append(("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),("scale",StandardScaler())]),numeric))
    if categorical: trans.append(("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="MISSING",keep_empty_features=True)),("onehot",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=100,sparse_output=True))]),categorical))
    return ColumnTransformer(trans,remainder="drop",sparse_threshold=.3)

def make_model(kind,protocol,params,seed=42):
    num,cat=(A_NUM,A_CAT) if protocol=="A" else (B_NUM,B_CAT)
    if kind=="constant": return DummyClassifier(strategy="prior")
    if kind=="scorecard": return WoeScorecard(num,cat,**params)
    if kind=="dti_rule": num,cat=["dti"],[]
    if kind=="fico_rule": num,cat=["fico_mid"],[]
    if kind in {"logistic","dti_rule","fico_rule"}:
        clf=LogisticRegression(solver="lbfgs",max_iter=400,**params)
    elif kind=="forest":
        clf=RandomForestClassifier(n_estimators=120,max_depth=9,min_samples_leaf=100,n_jobs=2,random_state=seed,**params)
    elif kind=="boosting":
        clf=LGBMClassifier(objective="binary",n_estimators=200,learning_rate=.04,verbosity=-1,n_jobs=2,
                           deterministic=True,force_col_wise=True,random_state=seed,**params)
    else: raise ValueError(kind)
    return Pipeline([("preprocess",prep(num,cat)),("model",clf)])

def logit(p):
    p=probs(p);return np.log(p/(1-p))

def predict_raw(model,X):return probs(model.predict_proba(X)[:,1])
def calibrator_fit(method,p,y):
    if method=="raw":return None
    if method=="sigmoid":return LogisticRegression(C=1e4,max_iter=300).fit(logit(p).reshape(-1,1),y)
    if method=="isotonic":return IsotonicRegression(out_of_bounds="clip").fit(p,y)
    raise ValueError(method)
def calibrate(method,cal,p):
    if method=="raw":return probs(p)
    if method=="sigmoid":return probs(cal.predict_proba(logit(p).reshape(-1,1))[:,1])
    return probs(cal.predict(p))
def predict_bundle(bundle,X):
    raw=predict_raw(bundle["estimator"],X)
    return raw,calibrate(bundle["calibration_method"],bundle["calibrator"],raw)

def get_part(root,name):
    manifest=load_json(root/"artifacts/private/split_manifest.json")
    path=root/"data/processed/splits"/(name+".parquet")
    if sha256(path)!=manifest["splits"][name]["private_split_sha256"]:raise ValueError(f"Partition hash mismatch: {name}")
    return pd.read_parquet(path)

def train(root):
    root,c=context(root);seed=c["seed"];start=time.monotonic()
    locked=root/"artifacts/private/model_lock.json"
    if locked.exists():raise FileExistsError("Model lock exists; never overwrite a locked experiment")
    tables=table_dir(root);priv=root/"artifacts/private";priv.mkdir(exist_ok=True,parents=True)
    train=get_part(root,"train");tune=get_part(root,"tune");cal=get_part(root,"calibration");policy=get_part(root,"policy")
    finaltrain=pd.concat([train,tune],ignore_index=True)
    inner=train[train.issue_date.lt(pd.Timestamp(c["inner_rolling_train_end_exclusive"]))]
    inner_val=train[train.issue_date.ge(pd.Timestamp(c["inner_rolling_train_end_exclusive"]))]
    runs={"A":[("constant",[{}]),("dti_rule",[{"C":1.0}]),("logistic",[{"C":.1},{"C":1.0}]),("scorecard",[{"C":1.0}]),
          ("forest",[{}]),("boosting",[{"num_leaves":15,"min_child_samples":100},{"num_leaves":31,"min_child_samples":150}])],
          "B":[("fico_rule",[{"C":1.0}]),("logistic",[{"C":.1},{"C":1.0}]),("scorecard",[{"C":1.0}]),
          ("boosting",[{"num_leaves":15,"min_child_samples":100},{"num_leaves":31,"min_child_samples":150}])]}
    tuning=[];calrows=[];policyrows=[];lockmodels=[];metrics=[]
    for protocol,choices in runs.items():
        for kind,candidates in choices:
            key=f"{protocol}_{kind}";t0=time.monotonic()
            print("Training",key,flush=True)
            # Small preset grid; evaluate two rolling-origin validation windows
            # only for models with alternative parameters. The holdout is never read.
            if len(candidates)>1:
                scores=[]
                for i,par in enumerate(candidates):
                    fold_scores=[]
                    for fit,evaldf,fold in [(inner,inner_val,"inner_2012"),(train,tune,"tune_2013H1")]:
                        model=make_model(kind,protocol,par,seed)
                        model.fit(matrix(fit,protocol),fit.y)
                        ap=average_precision_score(evaldf.y,predict_raw(model,matrix(evaldf,protocol)))
                        fold_scores.append(ap)
                        tuning.append(dict(model=key,candidate=i,parameters=str(par),fold=fold,ap=float(ap)))
                    scores.append(float(np.mean(fold_scores)))
                best=int(np.argmax(scores));par=candidates[best]
                for row in tuning:
                    if row["model"]==key:row["selected"]=row["candidate"]==best
            else:par=candidates[0]
            est=make_model(kind,protocol,par,seed)
            est.fit(matrix(finaltrain,protocol),finaltrain.y)
            cal_p=predict_raw(est,matrix(cal,protocol));pol_raw=predict_raw(est,matrix(policy,protocol))
            methods=["raw"] if kind=="constant" else ["raw","sigmoid","isotonic"]
            cals={};loss={}
            for method in methods:
                ca=calibrator_fit(method,cal_p,cal.y)
                pp=calibrate(method,ca,pol_raw)
                cals[method]=ca;loss[method]=float(brier_score_loss(policy.y,pp))
                calrows.append(dict(model=key,method=method,policy_brier=loss[method]))
            selected=min(methods,key=lambda m:(loss[m],methods.index(m)))
            for r in calrows:
                if r["model"]==key:r["selected"]=r["method"]==selected
            pol=calibrate(selected,cals[selected],pol_raw)
            threshold=float(np.quantile(pol,1-c["fixed_flag_fraction"],method="higher"))
            # Constant model cannot realize a fixed 10% capacity via a strict score threshold.
            bundle={"estimator":est,"protocol":protocol,"kind":kind,"calibration_method":selected,
                    "calibrator":cals[selected],"threshold":threshold,"parameters":par}
            fp=priv/(key+".joblib");joblib.dump(bundle,fp,compress=3)
            lockmodels.append(dict(model=key,protocol=protocol,kind=kind,parameters=par,calibration_method=selected,
                                   threshold=threshold,policy_flag_share=float((pol>=threshold).mean()),sha256=sha256(fp)))
            policyrows.append(dict(model=key,**metric_dict(policy.y,pol),raw_ap=float(average_precision_score(policy.y,pol_raw)),threshold=threshold,flagged_share=float((pol>=threshold).mean())))
            if kind=="scorecard":
                offset,bt=est.bin_table(c["scorecard_base_points"],c["scorecard_base_good_bad_odds"],c["scorecard_pdo"])
                # Small cells suppressed, coefficients and aggregate IV shown only for supported bins.
                keep=(bt.n>=c["minimum_report_group_n"]) & (bt.events>=c["minimum_report_group_events"]) & ((bt.n-bt.events)>=c["minimum_report_group_events"])
                bt[keep].to_csv(tables/(f"{key}_supported_bins.csv"),index=False)
                bt.groupby("feature",as_index=False).iv_component.sum().rename(columns={"iv_component":"information_value"}).to_csv(tables/(f"{key}_information_value.csv"),index=False)
                dump_json(tables/(f"{key}_points_offset.json"),{"offset":offset,"base_points":c["scorecard_base_points"],"base_odds":c["scorecard_base_good_bad_odds"],"PDO":c["scorecard_pdo"],"note":"Raw additive logistic score only; post-calibration probability-to-points need not be additive."})
            if kind=="logistic":
                prep_obj=est.named_steps["preprocess"];coef=est.named_steps["model"].coef_[0]
                pd.DataFrame(dict(feature=prep_obj.get_feature_names_out(),coefficient=coef,odds_ratio=np.exp(coef))).to_csv(tables/(f"{key}_coefficients.csv"),index=False)
            if kind=="boosting":
                # Permute whole engineered feature columns: one-hot groups stay intact.
                sample=policy.sample(min(10000,len(policy)),random_state=seed)
                imp=permutation_importance(est,matrix(sample,protocol),sample.y,scoring="average_precision",n_repeats=3,random_state=seed,n_jobs=1)
                pd.DataFrame(dict(feature=feature_names(protocol),ap_drop_mean=imp.importances_mean,ap_drop_sd=imp.importances_std)).sort_values("ap_drop_mean",ascending=False).to_csv(tables/(f"{key}_permutation.csv"),index=False)
            print("Locked",key,"seconds",round(time.monotonic()-t0,2),flush=True)
    # Shuffled-label negative control on development only; preserved as a diagnostic.
    rng=np.random.default_rng(seed);shuffled=rng.permutation(train.y.to_numpy())
    control=make_model("logistic","A",{"C":1.0},seed).fit(matrix(train,"A"),shuffled)
    control_ap=float(average_precision_score(tune.y,predict_raw(control,matrix(tune,"A"))))
    dump_json(tables/"negative_control.json",dict(shuffled_label_tune_ap=control_ap,tune_prevalence=float(tune.y.mean()),seed=seed))
    # Train-only association/selection diagnostics, with no test information.
    X=matrix(finaltrain,"A");num=X[A_NUM]
    num.corr(method="spearman").to_csv(tables/"train_spearman.csv")
    pd.DataFrame({"feature":X.columns,"missing_fraction":X.isna().mean().values,"distinct_values":X.nunique(dropna=True).values}).to_csv(tables/"train_feature_quality.csv",index=False)
    pd.DataFrame(tuning).to_csv(tables/"tuning_log.csv",index=False)
    pd.DataFrame(calrows).to_csv(tables/"calibration_selection.csv",index=False)
    pd.DataFrame(policyrows).to_csv(tables/"policy_validation.csv",index=False)
    # Freeze model selection, calibration, threshold and exact files before test.
    lock={"protocol_sha256":sha256(root/"configs/research_protocol.json"),
          "split_manifest_sha256":sha256(priv/"split_manifest.json"),"models":lockmodels,
          "training_n":len(finaltrain),"events":int(finaltrain.y.sum()),"fit_seconds":round(time.monotonic()-start,2),
          "selection":"Mean AP across 2012 inner and 2013H1 tune for candidates; fixed default for singleton models; refit train+tune; select posthoc calibration on policy Brier.",
          "test_access":"No holdout partition opened by train()."}
    dump_json(locked,lock);dump_json(tables/"model_lock_summary.json",{**lock,"models":[{k:v for k,v in r.items() if k!="sha256"} for r in lockmodels]})
    print("Model lock created",len(lockmodels),"models",flush=True)
