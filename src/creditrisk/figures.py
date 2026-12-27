"""All figures are original and rendered solely from saved aggregate tables."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FuncFormatter
from .common import context,load_json,table_dir

NAVY="#173653";TEAL="#087f8c";BLUE="#477cad";ORANGE="#cc6b46";GOLD="#ba8a2b";GRAY="#687b8e";LIGHT="#dce6eb"
COLORS={"A_constant":GRAY,"A_dti_rule":GOLD,"A_logistic":BLUE,"A_scorecard":TEAL,"A_forest":"#8268a6","A_boosting":NAVY,"B_fico_rule":"#a97b55","B_logistic":"#5d90bd","B_scorecard":"#37989c","B_boosting":ORANGE}
NAMES={"A_constant":"Constant","A_dti_rule":"DTI rule","A_logistic":"Logistic A","A_scorecard":"Scorecard A","A_forest":"Forest A","A_boosting":"Boosting A","B_fico_rule":"FICO-range rule B","B_logistic":"Logistic B","B_scorecard":"Scorecard B","B_boosting":"Boosting B"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,"axes.titleweight":"bold","axes.labelcolor":NAVY,"axes.edgecolor":"#c6d2da","axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":11,"xtick.color":"#45586a","ytick.color":"#45586a","axes.grid":True,"grid.alpha":.18,"grid.color":"#8b9dab","axes.axisbelow":True,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white","legend.frameon":False,"figure.titlesize":18,"figure.titleweight":"bold","text.color":NAVY})
def fig(nrows=1,ncols=1,size=(11,5)):
    return plt.subplots(nrows,ncols,figsize=size,layout="constrained")
def save(f,root,name):
    p=root/"reports/public/figures"/(name+".png");p.parent.mkdir(exist_ok=True,parents=True)
    f.savefig(p,dpi=160,bbox_inches="tight",pad_inches=.16);plt.close(f)
def pct(ax,axis="y"):
    getattr(ax,axis+"axis").set_major_formatter(PercentFormatter(1.0,decimals=0))
def compact(x,pos=None):
    return f"{x/1e6:.1f}m" if x>=1e6 else f"{x/1e3:.0f}k" if x>=1e3 else f"{x:.0f}"
def clean(s):
    return str(s).replace(".0","").replace("inf","∞").replace("[","").replace(")","").replace(", ","–")
def risk_axis(ax,d,title,horizontal=False):
    d=d.copy();lab=d.segment.map(clean).str.replace("_"," ").tolist();val=d.observed_rate.to_numpy();x=np.arange(len(d));err=np.vstack([val-d.ci_low,d.ci_high-val])
    if horizontal:
        ax.barh(x,val,color=TEAL,alpha=.88);ax.errorbar(val,x,xerr=err,fmt="none",ecolor=NAVY,capsize=3,lw=1)
        ax.set_yticks(x,lab);ax.invert_yaxis();ax.set_xlabel("Observed charge-off share");pct(ax,"x")
        ax.set_xlim(0,max(.05,float(d.ci_high.max())*1.19))
        for i,r in enumerate(d.itertuples()):ax.text(r.ci_high+.003,i,f"{r.n:,}",va="center",fontsize=8,color=GRAY)
    else:
        ax.plot(x,val,color=TEAL,marker="o",lw=2);ax.fill_between(x,d.ci_low,d.ci_high,color=TEAL,alpha=.17)
        ax.set_xticks(x,lab,rotation=25,ha="right");pct(ax);ax.set_ylabel("Observed share")
        ax.set_ylim(0,max(.04,float(d.ci_high.max())*1.18))
    ax.set_title(title,loc="left")
def make(root):
    root,c=context(root);t=table_dir(root);D=lambda n:pd.read_csv(t/(n+".csv"))
    s=load_json(t/"split_design.json");m=D("holdout_metrics");baseline=float(m.prevalence.iloc[0])
    # 01 population and temporal architecture
    f,axs=fig(1,2,(13,5.4));f.suptitle("From 2.26 million loans to a controlled historical cohort",x=.02,ha="left")
    ax=axs[0];vals=[s["source_rows"],s["eligible_before_status_filter"],s["resolved_rows"]];labels=["All accepted loans","Age / term screen","Canonical resolved"]
    bars=ax.barh(np.arange(3),vals,color=[NAVY,BLUE,TEAL]);ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.xaxis.set_major_formatter(FuncFormatter(compact));ax.set_xlabel("Loans");ax.set_title("Cohort attrition",loc="left");ax.set_xlim(0,vals[0]*1.19)
    for b,v in zip(bars,vals):ax.text(v+vals[0]*.02,b.get_y()+b.get_height()/2,f"{v:,}",va="center",fontsize=10)
    ax=axs[1];parts=list(s["splits"]);v=[s["splits"][p]["rows"] for p in parts]
    bars=ax.barh(range(5),v,color=[TEAL,BLUE,GOLD,"#6594a8",ORANGE]);ax.set_yticks(range(5),["Training","Tuning","Calibration","Policy validation","Locked holdout"]);ax.invert_yaxis();ax.xaxis.set_major_formatter(FuncFormatter(compact));ax.set_xlim(0,max(v)*1.2);ax.set_title("Ordered, non-overlapping origination windows",loc="left");ax.set_xlabel("Resolved loans")
    for b,p,n in zip(bars,parts,v):ax.text(n+max(v)*.015,b.get_y()+b.get_height()/2,f"{n:,}",va="center",fontsize=10)
    save(f,root,"01_cohort_and_split")
    # 02 source vintage: volume and unresolved status
    a=D("source_vintage_term");f,axs=fig(2,1,(12,8));f.suptitle("Origination growth and incomplete outcome observation",x=.02,ha="left")
    piv=a.pivot(index="year",columns="term_months",values="n").fillna(0)
    piv.plot(kind="bar",stacked=True,color=[TEAL,BLUE],ax=axs[0],width=.72);axs[0].yaxis.set_major_formatter(FuncFormatter(compact));axs[0].set_xlabel("");axs[0].set_ylabel("Loans");axs[0].legend(["36 months","60 months"],loc="upper left");axs[0].set_title("Historical origination volume by contractual term",loc="left");axs[0].tick_params(axis="x",rotation=0)
    for term,g in a.groupby("term_months"):axs[1].plot(g.year,g.unresolved_or_other_share,marker="o",lw=2,label=f"{term} months",color=TEAL if term==36 else BLUE)
    pct(axs[1]);axs[1].set_ylabel("Noncanonical / unresolved share");axs[1].set_xlabel("Origination year");axs[1].legend();axs[1].set_title("Newer vintages are less fully resolved; this is not a default-rate trend",loc="left")
    save(f,root,"02_origination_and_censoring")
    # 03 amount distribution and funding volume
    h=D("amount_histogram");f,axs=fig(1,2,(13,5.3));f.suptitle("Loan size and committed funding",x=.02,ha="left")
    allbands=list(dict.fromkeys(h.band));x=np.arange(len(allbands))
    for j,(key,lab,col) in enumerate([("loan_amnt","Listed loan amount",TEAL),("funded_amnt","Funded amount",BLUE)]):
        q=h[h.measure.eq(key)].set_index("band").reindex(allbands).n.fillna(0)
        axs[0].bar(x+(.18 if j else -.18),q,width=.36,label=lab,color=col)
    axs[0].set_xticks(x,[clean(v).replace(" ","") for v in allbands],rotation=45,ha="right",fontsize=8);axs[0].yaxis.set_major_formatter(FuncFormatter(compact));axs[0].set_ylabel("Loan observations");axs[0].set_title("Source distribution by amount band, USD",loc="left");axs[0].legend(fontsize=9)
    v=a.groupby("year")[["requested_or_listed_principal","committed_funding"]].sum()/1e9
    axs[1].plot(v.index,v.requested_or_listed_principal,lw=2.3,color=TEAL,label="Listed principal");axs[1].plot(v.index,v.committed_funding,ls="--",lw=2,color=BLUE,label="Funding")
    axs[1].set_title("Annual amounts by issue vintage",loc="left");axs[1].set_ylabel("Billions of nominal USD");axs[1].set_xlabel("Year");axs[1].legend()
    save(f,root,"03_loan_amounts")
    # 04 purpose, count and rates
    p=D("risk_by_purpose").sort_values("observed_rate",ascending=False).head(12);f,axs=fig(1,2,(14,7.4));f.suptitle("Loan purpose: volume, observed risk and uncertainty",x=.02,ha="left")
    risk_axis(axs[0],p,"Development cohort • Wilson 95% intervals; n at right",True)
    q=D("purpose_pricing").sort_values("n",ascending=False).head(10)
    axs[1].scatter(q.mean_nominal_rate,q.observed_rate,s=np.sqrt(q.n)*3,color=TEAL,alpha=.7,edgecolors="white")
    for i,r in enumerate(q.itertuples()):
        if r.purpose in {"debt_consolidation","credit_card","home_improvement","small_business"}:axs[1].annotate(r.purpose.replace("_"," "),(r.mean_nominal_rate,r.observed_rate),xytext=(5,8 if r.purpose!="credit_card" else -12),textcoords="offset points",fontsize=9)
    axs[1].set_title("Average contractual rate vs. observed charge-off",loc="left");axs[1].set_xlabel("Mean nominal interest rate (%)");axs[1].set_ylabel("Observed charge-off share");pct(axs[1]);axs[1].text(.01,.01,"Bubble area increases with volume. Rate is not return.",transform=axs[1].transAxes,fontsize=9,color=GRAY)
    save(f,root,"04_purpose_and_pricing")
    # 05 risk drivers; construct ordering from interval starts
    f,axs=fig(2,2,(13,8.2));f.suptitle("Risk drivers: descriptive associations in development data",x=.02,ha="left")
    def sort_band(d):
        d=d.copy();d["order"]=pd.to_numeric(d.segment.astype(str).str.extract(r"([0-9.]+)")[0],errors="coerce").fillna(1e12)
        return d.sort_values("order")
    for ax,name,title in zip(axs.ravel(),["income_band","dti_band","util_band","history_band"],["Annual income (USD)","Debt-to-income ratio (%)","Revolving utilization (%)","Credit-history age (years)"]):
        risk_axis(ax,sort_band(D("risk_by_"+name)),title)
    save(f,root,"05_credit_risk_drivers")
    # 06 historical policy indicators
    f,axs=fig(1,2,(12,5));f.suptitle("Existing lender policy measures help explain historical risk",x=.02,ha="left")
    risk_axis(axs[0],D("risk_by_grade").sort_values("segment"),"Contractual LendingClub grade")
    risk_axis(axs[1],sort_band(D("risk_by_fico_band")),"Initial FICO range midpoint")
    save(f,root,"06_grade_and_bureau_score")
    # 07 data quality and association
    f,axs=fig(1,2,(15,7));f.suptitle("Data quality checks and train-only variable associations",x=.02,ha="left")
    miss=D("missingness_by_year").set_index("year");im=axs[0].imshow(miss.T,aspect="auto",cmap="Blues",vmin=0,vmax=max(.01,float(miss.max().max())))
    axs[0].set_yticks(range(len(miss.columns)),[x.replace("_"," ") for x in miss.columns],fontsize=9);axs[0].set_xticks(range(len(miss)),miss.index);axs[0].set_title("Development missingness by issue year",loc="left");f.colorbar(im,ax=axs[0],format=PercentFormatter(1),shrink=.7)
    corr=pd.read_csv(t/"train_spearman.csv",index_col=0);im=axs[1].imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    axs[1].set_xticks(range(len(corr)),[s.replace("_"," ") for s in corr.columns],rotation=55,ha="right",fontsize=8);axs[1].set_yticks(range(len(corr)),[s.replace("_"," ") for s in corr.index],fontsize=8);axs[1].set_title("Spearman rank correlations: train + tune only",loc="left");f.colorbar(im,ax=axs[1],shrink=.7)
    for ax in axs:ax.grid(False)
    save(f,root,"07_missingness_and_associations")
    # 08 core discrimination comparison
    mm=m.sort_values("ap");f,axs=fig(1,2,(13,6.5));f.suptitle("Out-of-time model comparison • all 211,405 holdout loans",x=.02,ha="left")
    for ax,col,title,ref in [(axs[0],"ap","Average precision (primary metric)",baseline),(axs[1],"roc_auc","ROC-AUC (ranking discrimination)",.5)]:
        vals=mm[col].to_numpy();bars=ax.barh(range(len(mm)),vals,color=[COLORS[x] for x in mm.model]);ax.set_yticks(range(len(mm)),[NAMES[x] for x in mm.model],fontsize=9);ax.axvline(ref,ls="--",lw=1.5,color=GRAY,label=f"No-skill {ref:.3f}")
        ax.set_xlim(0,max(vals)*1.21);ax.set_title(title,loc="left");ax.legend(loc="lower right",fontsize=9)
        for b,v in zip(bars,vals):ax.text(v+.006,b.get_y()+b.get_height()/2,f"{v:.3f}",va="center",fontsize=9)
    save(f,root,"08_model_comparison")
    # 09 curves
    curves=D("holdout_curves");key=["A_dti_rule","A_logistic","A_scorecard","A_boosting","B_boosting"]
    f,axs=fig(1,2,(12,5.3));f.suptitle("Ranking quality on the locked later-vintage holdout",x=.02,ha="left")
    for ax,curve in zip(axs,["PR","ROC"]):
        for name in key:
            z=curves[(curves.curve==curve)&(curves.model==name)]
            ax.plot(z.x,z.y,label=NAMES[name],color=COLORS[name],lw=2)
        if curve=="PR":ax.axhline(baseline,ls="--",color=GRAY,label="Holdout prevalence");ax.set_xlabel("Recall");ax.set_ylabel("Precision");ax.set_ylim(0,1.02)
        else:ax.plot([0,1],[0,1],ls="--",color=GRAY,label="No-skill diagonal");ax.set_xlabel("False positive rate");ax.set_ylabel("True positive rate")
        ax.set_xlim(0,1);ax.set_title("Precision–recall" if curve=="PR" else "ROC curve",loc="left");ax.legend(fontsize=8,loc="lower right" if curve=="ROC" else "upper right")
    save(f,root,"09_pr_and_roc")
    # 10 calibration and risk deciles
    cal=D("holdout_calibration");dec=D("risk_deciles");f,axs=fig(1,2,(12,5.4));f.suptitle("Calibration and ordered risk bands",x=.02,ha="left")
    ax=axs[0];ax.plot([0,.5],[0,.5],color=GRAY,ls="--",label="Perfect calibration")
    for k in ["A_logistic","A_scorecard","A_boosting","B_boosting"]:
        z=cal[cal.model==k];ax.plot(z.predicted,z.observed,lw=2,marker="o",color=COLORS[k],label=NAMES[k])
    ax.legend(fontsize=8);ax.set_xlabel("Mean prediction in supported bin");ax.set_ylabel("Observed charge-off share");pct(ax);pct(ax,"x");ax.set_title("Reliability (unsupported bins omitted)",loc="left")
    ax=axs[1]
    for k in ["A_scorecard","A_boosting","B_boosting"]:
        z=dec[dec.model==k];ax.plot(z.risk_decile,z.observed,marker="o",label=NAMES[k],lw=2,color=COLORS[k])
    ax.axhline(baseline,color=GRAY,ls="--",label="Holdout prevalence");ax.set_xlabel("Risk decile (1 = highest predicted risk)");ax.set_ylabel("Observed charge-off share");pct(ax);ax.set_xticks(range(1,11));ax.legend(fontsize=8);ax.set_title("Ranking by equal-size score bands",loc="left")
    save(f,root,"10_calibration_and_deciles")
    # 11 screening tradeoffs
    caps=D("holdout_rank_capture");screen=D("holdout_frozen_screen");f,axs=fig(1,2,(13,5.5));f.suptitle("Hypothetical screening: ranking capacity vs. frozen thresholds",x=.02,ha="left")
    ax=axs[0]
    for k in ["A_scorecard","A_boosting","B_boosting","B_scorecard"]:
        z=caps[caps.model==k];ax.plot(z.fraction,z.capture,marker="o",lw=2,color=COLORS[k],label=NAMES[k])
    ax.plot([.05,.2],[.05,.2],ls="--",color=GRAY,label="Random ranking expectation");pct(ax);pct(ax,"x");ax.set_title("Equal-capacity ranking (descriptive)",loc="left");ax.set_xlabel("Top-risk fraction");ax.set_ylabel("Observed charge-offs captured");ax.legend(fontsize=8)
    ax=axs[1]
    keys=["A_scorecard","A_boosting","A_logistic","A_forest","B_scorecard","B_boosting"]
    offsets={"A_scorecard":(-88,-14),"A_boosting":(8,4),"A_logistic":(4,5),"A_forest":(7,-13),"B_scorecard":(-78,8),"B_boosting":(8,6)}
    for k in keys:
        r=screen[screen.model==k].iloc[0];ax.scatter(r.flagged_share,r.recall,s=85,color=COLORS[k],label=NAMES[k],edgecolor="white",linewidth=.7)
    ax.axvline(.1,ls="--",color=GRAY,label="Validation capacity reference");ax.set_xlim(.065,.17);pct(ax);pct(ax,"x");ax.set_xlabel("Holdout fraction flagged");ax.set_ylabel("Observed charge-offs captured");ax.set_title("Frozen policy threshold (preselected on validation)",loc="left");ax.legend(loc="center right",fontsize=8)
    save(f,root,"11_screening_tradeoffs")
    # 12 explainability and variable selection
    iv=D("A_scorecard_information_value").sort_values("information_value").tail(10);imp=D("A_boosting_permutation").sort_values("ap_drop_mean").tail(10)
    f,axs=fig(1,2,(13,5.9));f.suptitle("Transparent variables and nonlinear model sensitivity",x=.02,ha="left")
    axs[0].barh(iv.feature.str.replace("_"," "),iv.information_value,color=TEAL);axs[0].set_title("Scorecard: training information value",loc="left");axs[0].set_xlabel("Information value (descriptive)")
    axs[1].barh(imp.feature.str.replace("_"," "),imp.ap_drop_mean,color=NAVY,xerr=imp.ap_drop_sd,alpha=.88);axs[1].set_title("Booster: policy-window permutation importance",loc="left");axs[1].set_xlabel("Mean decrease in average precision (3 repeats)")
    save(f,root,"12_explainability")
    # 13 drift and temporal stability
    drift=D("feature_drift").sort_values("psi");mon=D("monthly_performance");f,axs=fig(1,2,(14,6.3));f.suptitle("Feature drift and temporal model stability",x=.02,ha="left")
    axs[0].barh(drift.feature.str.replace("_"," "),drift.psi,color=[ORANGE if x>=.1 else TEAL for x in drift.psi]);axs[0].set_xlabel("PSI (train-defined bins)");axs[0].set_title("Train-to-holdout feature shift",loc="left")
    for k in ["A_scorecard","A_boosting","B_boosting"]:
        z=mon[mon.model==k];axs[1].plot(z.month,z.ap,color=COLORS[k],marker="o",label=NAMES[k],lw=2)
    z=mon[mon.model=="A_boosting"];axs[1].plot(z.month,z.prevalence,ls="--",color=GRAY,label="Event prevalence");axs[1].tick_params(axis="x",rotation=55,labelsize=8);axs[1].set_ylabel("Average precision");axs[1].set_title("Later-vintage monthly discrimination",loc="left");axs[1].legend(fontsize=8)
    save(f,root,"13_drift_and_stability")
    # 14 comparisons uncertainty
    q=D("paired_bootstrap");f,ax=fig(size=(10,3.6));f.suptitle("Paired AP improvements with exploratory month-block uncertainty",x=.02,ha="left")
    y=np.arange(len(q));x=q.ap_difference.to_numpy();lo=x-q.ci_95_lower;hi=q.ci_95_upper-x
    ax.errorbar(x,y,xerr=np.vstack([lo,hi]),fmt="o",markersize=9,color=TEAL,ecolor=NAVY,capsize=5,lw=2)
    ax.set_yticks(y,["A booster vs A scorecard","B booster vs A booster"]);ax.invert_yaxis();ax.axvline(0,ls="--",color=GRAY);ax.set_xlabel("Paired average-precision difference (95% percentile interval)");ax.set_xlim(min(-.004,float(q.ci_95_lower.min())-.003),float(q.ci_95_upper.max())+.008)
    for i,r in enumerate(q.itertuples()):ax.text(r.ci_95_upper+.001,i,f"{r.ap_difference:+.4f}",va="center",fontsize=10)
    save(f,root,"14_uncertainty")
    # 15 illustrative loss exposure
    scen=D("scenario_exposure");f,ax=fig(size=(10,4.8));f.suptitle("Illustrative scenario-weighted principal exposure",x=.02,ha="left")
    for k in ["A_scorecard","A_boosting","B_boosting"]:
        z=scen[scen.model==k];ax.plot(z.lgd_assumption,z.predicted_weighted_principal_proxy_retained/1e6,marker="o",lw=2,color=COLORS[k],label=NAMES[k])
    pct(ax,"x");ax.set_xlabel("Hypothetical LGD assumption");ax.set_ylabel("Scenario-weighted retained principal proxy (USD millions)");ax.legend();ax.set_title("Origination principal is not exposure at default; values are not expected accounting losses",loc="left",fontsize=10)
    save(f,root,"15_scenario_exposure")
    print("Generated 15 figures from aggregate tables",flush=True)
