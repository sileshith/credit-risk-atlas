"""Post-lock diagnostics and benchmark-inspired EDA, aggregate inputs only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .figures import fig,save,pct,NAVY,TEAL,ORANGE,BLUE,GRAY,LIGHT

def make(root):
    root=Path(root); T=root/'reports/public/tables'; D=lambda name:pd.read_csv(T/(name+'.csv'))
    d=D('vintage_label_comparison'); f,ax=fig(size=(11,5.4))
    ax.plot(d.year,d.resolved_chargeoff_rate,'o-',color=TEAL,label='Canonical resolved-only charge-off')
    ax.plot(d.year,d.composite_bad_rate,'s--',color=ORANGE,label='Benchmark-inspired composite bad')
    ax.plot(d.year,d.unresolved_share,'^:',color=GRAY,label='Noncanonical / unresolved share')
    ax.set(title='Label choices change the apparent risk trend',xlabel='Origination year (all source 36-month loans)',ylabel='Share');pct(ax);ax.legend()
    save(f,root,'16_label_and_vintage')
    d=D('income_purpose_risk'); order=d.groupby('purpose').n.sum().sort_values(ascending=False).index[:10]
    labels=['≤ $100k','$100k–$200k','> $200k']; p=d.pivot(index='purpose',columns='income_band',values='observed_rate').reindex(index=order,columns=labels)
    n=d.pivot(index='purpose',columns='income_band',values='n').reindex(index=order,columns=labels)
    f,ax=fig(size=(9.5,6.6)); im=ax.imshow(p,cmap='YlOrBr',vmin=0,vmax=max(.25,np.nanmax(p.to_numpy())),aspect='auto')
    ax.set_xticks(range(3),labels);ax.set_yticks(range(len(p)),[x.replace('_',' ') for x in p.index]);ax.grid(False)
    for i in range(len(p)):
        for j in range(3):
            v=p.iloc[i,j]
            ax.text(j,i,'—' if pd.isna(v) else f'{v:.1%}  |  n={n.iloc[i,j]:,.0f}',ha='center',va='center',fontsize=9,color='white' if v>.21 else NAVY)
    cb=f.colorbar(im,ax=ax,shrink=.75);cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('Income × loan purpose: observed charge-off (development)',loc='left');ax.set_xlabel('Suppressed cells: n < 200 or fewer than 10 events / non-events')
    save(f,root,'17_income_purpose')
    d=D('grade_risk_exposure');f,axs=fig(1,2,(12,5.4));f.suptitle('Grade links observed risk and booked principal')
    x=np.arange(len(d)); ax=axs[0];ax.errorbar(x,d.observed_rate,yerr=[d.observed_rate-d.ci_low,d.ci_high-d.observed_rate],fmt='o-',color=TEAL,capsize=3,label='Charge-off share')
    ax.plot(x,d.chargeoff_principal_share,'s--',color=ORANGE,label='Charge-off originated principal share');ax.set_xticks(x,d.grade);pct(ax);ax.set(title='Risk and principal share',xlabel='Grade');ax.legend(fontsize=9)
    ax=axs[1];ax.bar(x,d.originated_principal/1e9,color=BLUE);ax.set_xticks(x,d.grade);ax.set(title='Originated principal',xlabel='Grade',ylabel='USD billions');save(f,root,'18_grade_exposure')
    d=D('region_monitoring');f,ax=fig(size=(10,4.7));d=d.sort_values('observed_rate')
    ax.errorbar(d.observed_rate,range(len(d)),xerr=[d.observed_rate-d.ci_low,d.ci_high-d.observed_rate],fmt='o',color=TEAL,capsize=4)
    ax.set_yticks(range(len(d)),[f'{r.region}  (n={r.n:,})' for r in d.itertuples()]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1));ax.set(xlabel='Observed share, Wilson 95% intervals',title='Five broad regions: development monitoring only');save(f,root,'19_region_monitoring')
    d=D('extended_threshold_metrics');f,axs=fig(1,3,(13,4.9));f.suptitle('Accuracy can hide the minority class: locked holdout')
    for ax,(m,rule,title) in zip(axs,[('A_constant','fixed_0.5','All good at 0.5'),('A_boosting','frozen_policy','A boosting, frozen'),('B_boosting','frozen_policy','B boosting, frozen')]):
        r=d[(d.model==m)&(d.rule==rule)].iloc[0]; mat=np.array([[r.tn,r.fp],[r.fn,r.tp]])
        shares=mat/mat.sum(axis=1,keepdims=True);ax.imshow(shares,cmap='Blues',vmin=0,vmax=1);ax.grid(False)
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{mat[i,j]:,}\n{shares[i,j]:.1%}',ha='center',va='center',fontsize=12,color='white' if shares[i,j]>.55 else NAVY)
        ax.set_xticks([0,1],['Pass','Flag']);ax.set_yticks([0,1],['Paid','Charge-off']);ax.set_title(title+'\nRecall '+f'{r.recall:.1%}',fontsize=12)
    save(f,root,'20_confusion_matrices')
    d=D('calibration_diagnostics').set_index('model').loc[['A_dti_rule','A_logistic','A_scorecard','A_boosting','B_fico_rule','B_logistic','B_scorecard','B_boosting']]
    f,axs=fig(1,2,(12,5.2));f.suptitle('Probability diagnostics after the lock: descriptive only')
    for ax,col,title in zip(axs,['ece_10_uniform','brier_skill_vs_frozen_constant'],['Calibration error (lower is better)','Brier skill vs. frozen constant (higher is better)']):
        ax.barh(range(len(d)),d[col],color=[TEAL]*4+[ORANGE]*4);ax.set_yticks(range(len(d)),[s.replace('_',' ') for s in d.index]);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1));ax.set_title(title,fontsize=12)
    save(f,root,'21_calibration_diagnostics')
    d=D('development_challengers');f,axs=fig(1,2,(13,5.3));f.suptitle('Post-hoc developmental challengers: no holdout evaluation')
    for ax,col,title in zip(axs,['ap','gini'],['Average precision','Gini discrimination']):
        ax.barh(range(len(d)),d[col],color=[GRAY,TEAL,BLUE,TEAL,ORANGE,BLUE]);ax.set_yticks(range(len(d)),d.model);ax.invert_yaxis();ax.set_xlim(0,max(d[col])*1.23);ax.set_title(title)
        for i,v in enumerate(d[col]):ax.text(v+.003,i,f'{v:.3f}',va='center',fontsize=9)
    save(f,root,'22_development_challengers')
    d=D('income_monitoring_holdout');d=d[d.model.isin(['A_boosting','B_boosting'])];f,axs=fig(1,2,(12,5.1));f.suptitle('Income segment monitoring: risk, predictions and frozen screening')
    for ax,m in zip(axs,['A_boosting','B_boosting']):
        q=d[d.model.eq(m)].set_index('income_band').reindex(labels);x=np.arange(3)
        ax.bar(x-.22,q.prevalence,.22,label='Observed',color=NAVY);ax.bar(x,q.mean_predicted,.22,label='Mean prediction',color=TEAL);ax.bar(x+.22,q.flagged_share,.22,label='Flagged',color=ORANGE)
        ax.set_xticks(x,labels);pct(ax);ax.set_title(m.replace('_',' '));ax.legend(fontsize=8)
    save(f,root,'23_income_monitoring')
    print('Generated eight extension figures from aggregate tables.')
if __name__=='__main__':make(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
