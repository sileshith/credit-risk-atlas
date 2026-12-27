// Run with a locally available @oai/artifact-tool installation.
// Project figures and CSV files remain the auditable sources of evidence.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const root=path.resolve(process.env.CREDITRISK_ROOT||process.cwd());
const out=path.resolve(process.env.CREDITRISK_DECK_WORK||'./presentation-build');
const helperDir=process.env.PRESENTATION_SKILL_DIR;
const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(path.join(helperDir,'container_tools/artifact_tool_utils.mjs')).href);
const T=path.join(root,'reports/public/tables'),F=path.join(root,'reports/public/figures');
await fs.mkdir(out,{recursive:true});
function parseCsv(src){const a=[];let r=[],v='',q=false;for(let i=0;i<src.length;i++){const c=src[i];if(c==='"'){if(q&&src[i+1]==='"'){v+='"';i++}else q=!q}else if(c===','&&!q){r.push(v);v=''}else if(c==='\n'&&!q){r.push(v.replace(/\r$/,''));a.push(r);r=[];v=''}else v+=c}if(v||r.length){r.push(v);a.push(r)}const h=a.shift();return a.filter(r=>r.length===h.length).map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])))}
const data=async n=>parseCsv(await fs.readFile(path.join(T,n+'.csv'),'utf8'));
const metrics=await data('holdout_metrics'), thresholds=await data('extended_threshold_metrics'), challenges=await data('development_challengers');
const split=JSON.parse(await fs.readFile(path.join(T,'split_design.json'),'utf8'));
const rep=JSON.parse(await fs.readFile(path.join(T,'full_reproduction_check.json'),'utf8'));
const a=metrics.find(r=>r.model==='A_boosting'), b=metrics.find(r=>r.model==='B_boosting'), base=metrics[0];
const fa=thresholds.find(r=>r.model==='A_boosting'&&r.rule==='frozen_policy'), fb=thresholds.find(r=>r.model==='B_boosting'&&r.rule==='frozen_policy');
const f3=v=>Number(v).toFixed(3), f4=v=>Number(v).toFixed(4), pc=(v,d=1)=>(Number(v)*100).toFixed(d)+'%', int=v=>Number(v).toLocaleString('en-US');
const C={navy:'#173653',teal:'#087F8C',orange:'#CC6B46',gray:'#5B7080',white:'#FFFFFF',pale:'#F0F5F7',line:'#D6E2E7',black:'#1C2D37'};
const ppt=Presentation.create({slideSize:{width:1280,height:720}});
const FONT='Arial';
let slideNo=0;
function box(s,name,x,y,w,h,fill='none',stroke='none'){return s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:stroke,width:stroke==='none'?0:1}})}
function txt(s,name,value,x,y,w,h,size=20,color=C.navy,bold=false,align='left'){
 const t=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 t.text=value;t.text.style={typeface:FONT,fontSize:size+'pt',color,bold,alignment:align,verticalAlignment:'top',insets:0,wrap:'square',autoFit:'none'};return t;
}
function notes(s,cues,sources){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
function page(title,sub,source,cues=[],refs=[]){
 const s=ppt.slides.add();slideNo++;s.background.fill=C.white;
 box(s,'Top accent',0,0,1280,7,C.teal);
 txt(s,'Title',title,60,34,1160,54,29,C.navy,true);
 txt(s,'Subtitle',sub,62,97,1156,45,16,C.gray);
 box(s,'Footer line',60,665,1160,1,C.line);
 txt(s,'Source',source,60,674,1090,27,10,C.gray);
 txt(s,'Slide number',String(slideNo).padStart(2,'0'),1170,674,48,22,11,C.gray,true,'right');
 notes(s,cues,refs);return s;
}
async function image(s,name,x=65,y=150,w=1150,h=485){
 s.images.add({blob:new Uint8Array(await fs.readFile(path.join(F,name+'.png'))),contentType:'image/png',alt:name.replaceAll('_',' '),fit:'contain',position:{left:x,top:y,width:w,height:h}});
}
async function chartPage(title,sub,name,source,cues,refs){const s=page(title,sub,source,cues,refs);await image(s,name);return s}
function detail(s,x,y,w,head,body,accent=C.teal){
 box(s,'Accent',x,y,5,91,accent);txt(s,'Panel heading',head,x+20,y,w-20,34,20,C.navy,true);txt(s,'Detail',body,x+20,y+40,w-20,83,17,C.gray);
}
function kpi(s,x,y,w,num,label,body,col=C.teal){
 box(s,'KPI background',x,y,w,187,C.pale);box(s,'KPI accent',x,y,w,5,col);
 txt(s,'KPI number',num,x+20,y+18,w-40,65,37,col,true);
 txt(s,'KPI label',label,x+20,y+89,w-40,31,17,C.navy,true);
 txt(s,'KPI context',body,x+20,y+123,w-40,56,13,C.gray);
}
function addBar(s,cats,vals,x,y,w,h,seriesName='Average precision',color=C.teal,max=30){
 s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories:cats,series:[{name:seriesName,values:vals,fill:color}],barOptions:{direction:'column',grouping:'clustered',gapWidth:75},hasLegend:false,
 dataLabels:{showValue:true,position:'outEnd',textStyle:{typeface:FONT,fontSize:'14pt',color:C.navy}},
 xAxis:{textStyle:{typeface:FONT,fontSize:'13pt',color:C.gray}},yAxis:{min:0,max, textStyle:{typeface:FONT,fontSize:'12pt',color:C.gray},majorGridlines:{style:'solid',fill:C.line,width:1}}});
}
const bench='Janio Martinez Bachmann, Lending Club || Risk Analysis and Metrics, Kaggle v68, reviewed Dec 26 2026, https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics';
const dataset='Wordsforthewise, Lending Club accepted loans archive 2007–2018 Q4, https://www.kaggle.com/datasets/wordsforthewise/lending-club';
const source=(f)=>'Atlas aggregate evidence: reports/public/tables/'+f;
{
 const s=ppt.slides.add();slideNo++;s.background.fill=C.navy;
 box(s,'Teal stripe',0,0,24,720,C.teal);
 txt(s,'Project title','CreditRisk Atlas',75,142,1115,95,54,C.white,true);
 txt(s,'Subtitle','Historical consumer credit risk\nScorecards, machine learning and temporal validation',80,258,1060,124,29,C.white);
 box(s,'Cover division',82,421,950,2,C.teal);
 txt(s,'Author','Sileshi T. Hirpa  |  Independent applied data science research',80,452,1080,38,19,C.white,true);
 txt(s,'Date and scope','December 2026  •  Research portfolio walkthrough  •  Accepted loans only',80,505,1100,43,16,'#C7DDE3');
 notes(s,['Introduce the research question: how well can historical booked loans be ranked using conservative features versus existing lender policy information?','This is an accepted-loan retrospective benchmark, not a live underwriting or proprietary scoring product.'],[dataset,'Atlas research notebook, model card and protocol.']);
}
{
 const s=page('Executive summary','Common locked, later-vintage evaluation: 211,405 resolved loans','Source: holdout_metrics.csv, holdout_frozen_screen.csv',['Begin with average precision (AP); the constant baseline equals event prevalence.','B includes booked policy attributes; the difference is conditional information value. Both probability forecasts underestimate observed frequency.'],[source('holdout_metrics.csv'),source('holdout_frozen_screen.csv')]);
 kpi(s,62,158,365,pc(base.prevalence,2),'Observed charge-off share','31,069 charge-offs on the later-vintage holdout.',C.gray);
 kpi(s,457,158,365,f4(a.ap),'Protocol A AP','Conservative borrower and credit attributes.',C.teal);
 kpi(s,852,158,366,f4(b.ap),'Protocol B AP','Adds historical booked terms and lender risk signals.',C.orange);
 detail(s,65,390,1135,'Ranking improves, calibration remains imperfect', 'The frozen A policy flags '+pc(fa.flagged_share,2)+' and captures '+pc(fa.recall,2)+' of charge-offs. B captures '+pc(fb.recall,2)+' while flagging '+pc(fb.flagged_share,2)+'.');
 detail(s,65,528,1135,'Research boundary','A retrospective resolved-loan cohort cannot estimate a fixed-horizon default probability for every applicant.',C.orange);
}
{
 const s=page('What the Kaggle benchmark teaches','Preserve rich EDA while strengthening outcome definition and evaluation','Source: original Kaggle notebook v68; reviewed December 26, 2026',['Author’s original rendered v68 had 887,379 rows and 74 columns. It treated current loans as good under a composite label and discussed the accuracy trap.','Do not compare accuracy directly between the two datasets or claim a direct numerical win. The AI-assisted course-copy review suggested a 66×66 network. v68 described a different network.'],[bench,dataset]);
 kpi(s,62,157,365,'92.401%','Majority accuracy','Original composite target, approximately 7.6% bad.',C.gray);
 kpi(s,457,157,365,'92.400%','Reported logistic accuracy','Almost indistinguishable from majority prediction.',C.orange);
 kpi(s,852,157,366,'67.82%','Current loans','Unresolved status is not evidence of repayment.',C.teal);
 detail(s,65,390,555,'Adapt the EDA','Purpose and pricing, income bands, origination vintage, grade and broad regional views.');
 detail(s,660,390,550,'Upgrade validation','Mature-cohort proxy, chronological partitions, AP/KS/Gini, calibration, locked thresholds.');
 txt(s,'Comparison caveat','Different data, target, and study dates: these are methodological comparisons.',65,565,1150,48,18,C.orange,true);
}
await chartPage('Define the cohort before training','Age/term screen restricts the study to older-vintage, resolved 36-month loans','01_cohort_and_split','Source: split_design.json; original aggregate visualization',['2,260,668 accepted rows were staged. Age and term screen retains 455,791; 454,535 have canonical fully-paid/charged-off outcomes.','Latest origination month is only a proxy for observation cutoff. The 36-month term plus six-month margin does not establish dated default events.'],[dataset,source('split_design.json')]);
{
 const s=page('Five chronological partitions prevent test reuse','The original lock and feature registry remain unchanged','Source: split_design.json and model_lock_summary.json',['Train fits preprocessing/models. Tune chooses candidates. Separate later partitions fit calibration and choose thresholds. Holdout is evaluated after lock.','This is origination order, not guaranteed label-availability order. No borrower-level split possible because IDs are absent.'],[source('split_design.json'),source('model_lock_summary.json')]);
 const ps=[['Train','2009–2012','Fit preprocessing'],['Tune','Jan–Jun 2013','Select model'],['Calibration','Jul–Dec 2013','Fit PD mapping'],['Policy','Jan–Jun 2014','Freeze threshold'],['Holdout','Jul 2014–Jun 2015','Locked evaluation']];
 const keys=['train','tune','calibration','policy','holdout'];
 for(let i=0;i<5;i++){const x=64+i*232,w=215;box(s,'Window',x,190,w,264,i===4?'#FBEDE8':C.pale);box(s,'Window accent',x,190,w,7,i===4?C.orange:C.teal);txt(s,'Window label',ps[i][0],x+12,215,w-24,43,20,C.navy,true);txt(s,'Window dates',ps[i][1],x+12,270,w-24,54,16,C.gray);txt(s,'Window loans',int(split.splits[keys[i]].rows),x+12,330,w-24,46,25,i===4?C.orange:C.teal,true);txt(s,'Window purpose',ps[i][2],x+12,390,w-24,45,15,C.navy)}
 txt(s,'Caveat','The split follows origination dates. Historical label-availability dates remain unknown.',66,507,1150,74,21,C.gray);
}
await chartPage('Outcome definitions alter apparent vintage risk','Benchmark-inspired composite vs canonical resolved-only rates; all source 36-month loans','16_label_and_vintage','Source: vintage_label_comparison.csv',['The noncanonical share rises in newer vintages. Including current loans as good can change the apparent risk trend.','These are descriptions of different denominators, not competing estimates of future default.'],[source('vintage_label_comparison.csv'),bench]);
await chartPage('Origination grew sharply across vintages','Source loan amounts and committed funding in nominal US dollars','03_loan_amounts','Source: source_vintage_term.csv; amount_histogram.csv',['Loan sizes and funding grew substantially. Follow-up periods differ by vintage. These source-level descriptive figures are not all in the modeled cohort.'],[source('source_vintage_term.csv'),source('amount_histogram.csv')]);
await chartPage('Purpose links loan demand, pricing and risk','Development-cohort charge-off shares use supported Wilson intervals','04_purpose_and_pricing','Source: risk_by_purpose.csv; purpose_pricing.csv',['Show distribution across purposes, risk and pricing. Rate reflects historical contracts and borrower/policy composition, not realized returns.'],[source('risk_by_purpose.csv'),source('purpose_pricing.csv')]);
await chartPage('Income and purpose add segmentation context','Development cohort only; cross-cells require at least 200 loans and 10 events/non-events','17_income_purpose','Source: income_purpose_risk.csv; benchmark-inspired original chart',['Use bands to understand composition and compare within loan purpose. Cells with inadequate support are suppressed.','Later experiments show continuous income performs better than three bands in a matched logistic comparison.'],[source('income_purpose_risk.csv'),bench]);
await chartPage('Historical grade embeds lender information','Grade-based risk and originated principal; no realized-loss claim','18_grade_exposure','Source: grade_risk_exposure.csv',['Grade is a lender policy output and excluded from Protocol A. It is a Protocol B descriptive signal.','Originated principal on charge-off loans is not exposure at default, realized loss or profitability.'],[source('grade_risk_exposure.csv')]);
{
 const s=page('Compare feature scopes, then model families','Separate borrower attributes from the existing lender’s contractual and policy signal','Source: feature_registry.csv; research_protocol.json; model card',['Protocol A is a conservative proxy and still lacks verified point-in-time availability. Protocol B includes terms and lender risk indicators.','Evaluate constant and DTI baselines, logistic, WOE scorecard, forest and LightGBM; B additionally has initial FICO-range midpoint rule. No location inputs.'],['configs/feature_registry.csv','configs/research_protocol.json','docs/model_card.md']);
 box(s,'A background',64,164,557,269,C.pale);box(s,'B background',654,164,562,269,'#FBEDE8');
 txt(s,'A heading','A  |  14 attributes',85,184,510,44,25,C.teal,true);
 txt(s,'A inputs','Income, debt-to-income, utilization, credit history, inquiries and account characteristics.',85,244,510,115,21,C.navy);
 txt(s,'A limitation','Conservative availability proxy',85,390,510,27,15,C.gray,true);
 txt(s,'B heading','B  |  21 attributes',675,184,520,44,25,C.orange,true);
 txt(s,'B inputs','A plus booked terms, lender grade/rate, initial FICO-range midpoint and related policy information.',675,244,515,115,21,C.navy);
 txt(s,'B limitation','Historical policy-enriched comparison',675,390,515,27,15,C.gray,true);
 txt(s,'Comparator', 'Constant  •  DTI / FICO-range rules  •  Logistic  •  WOE scorecard  •  Forest  •  LightGBM',65,485,1150,77,20,C.navy,true);
}
{
 const s=page('Holdout discrimination favors boosting modestly','Average precision × 100; same 211,405 loans for every original model','Source: holdout_metrics.csv; editable chart and selected ROC-AUC/KS values',['AP is the primary metric; constant equals 14.70% prevalence. A scorecard and booster are close. B improves conditional ranking with richer inputs.','B FICO-range-only rule AP is 0.1841; it is not a reconstruction of a proprietary FICO score.'],[source('holdout_metrics.csv')]);
 const chosen=['A_constant','A_dti_rule','A_logistic','A_scorecard','A_forest','A_boosting','B_fico_rule','B_logistic','B_scorecard','B_boosting'];
 addBar(s,['Constant','DTI','LR A','WOE A','RF A','LGBM A','FICO B','LR B','WOE B','LGBM B'],chosen.map(m=>+(100*Number(metrics.find(r=>r.model===m).ap)).toFixed(2)),68,151,1140,375,'Average precision × 100',C.teal,30);
 txt(s,'Selected results','A boosting: ROC-AUC '+f4(a.roc_auc)+'  |  KS '+f4(a.ks),70,551,565,58,18,C.teal,true);
 txt(s,'Selected results B','B boosting: ROC-AUC '+f4(b.roc_auc)+'  |  KS '+f4(b.ks),651,551,565,58,18,C.orange,true);
}
await chartPage('The accuracy trap is visible in confusion matrices','Default 0.5 cutoff vs thresholds frozen on the policy window','20_confusion_matrices','Source: extended_threshold_metrics.csv',['At 0.5 the all-good baseline reaches 85.30% accuracy while capturing zero charge-offs.','The boosters at 0.5 likewise scarcely flag any events. Frozen thresholds capture more events at a limited review workload but miss most charge-offs.'],[source('extended_threshold_metrics.csv')]);
await chartPage('Probability estimates still understate observed risk','Out-of-time reliability and risk deciles, not recalibration on holdout','10_calibration_and_deciles','Source: holdout_calibration.csv; risk_deciles.csv; holdout_metrics.csv',['Observed frequency is 14.70%; A predicted mean is approximately 12.38% and B 12.13%. Explore Brier, ECE, intercept and slope in the notebook.','Calibration slope/intercept diagnostics use holdout outcomes for description only, not to change predictions.'],[source('holdout_calibration.csv'),source('risk_deciles.csv'),source('calibration_diagnostics.csv')]);
await chartPage('Frozen thresholds illustrate limited-capacity review','A captures '+pc(fa.recall,2)+' of charge-offs at '+pc(fa.flagged_share,2)+' flagged; B captures '+pc(fb.recall,2)+' at '+pc(fb.flagged_share,2),'11_screening_tradeoffs','Source: holdout_rank_capture.csv; holdout_frozen_screen.csv',['Frozen thresholds are learned on policy validation. Actual holdout flag shares differ because scores drift. Same-capacity ranking curves are descriptive only.','Precision is '+pc(fa.precision,2)+' for A and '+pc(fb.precision,2)+' for B. Do not treat flagging as prevented losses.'],[source('holdout_rank_capture.csv'),source('holdout_frozen_screen.csv')]);
await chartPage('Explainability remains a scorecard advantage','Weight of evidence, information value and permutation importance','12_explainability','Source: A_scorecard_information_value.csv; A_boosting_permutation.csv; corresponding B tables',['WOE is log non-event share divided by event share, with smoothing. Generic score points use 600 base points, 50:1 good/bad odds and 20 points to double odds.','The score is educational and is not FICO. Importance is associative rather than causal.'],['Atlas scorecard module and supported-bin tables',source('A_scorecard_information_value.csv'),source('A_boosting_permutation.csv')]);
{
 const s=page('Development-only challenger experiments','Fit: 111,877 train/tune loans; evaluate: 71,955 reused policy-window loans; AP × 100','Source: development_challengers.csv; raw probabilities, not locked holdout',['The original model lock is unchanged. The 66×66 MLP is an exploratory experiment suggested in the AI-assisted critique, not an exact Kaggle v68 reproduction. It reached the fixed 10-epoch limit.','Monotonic directions are domain hypotheses. Matched continuous income scored better than bands. Results are post-hoc observations, not independent test evidence.'],[source('development_challengers.csv'),source('monotonic_constraint_spec.json'),bench]);
 addBar(s,['Constant','LGBM free','LGBM mono','LR continuous','LR bands','MLP 66×66'],challenges.map(r=>+(100*Number(r.ap)).toFixed(2)),65,151,1150,380,'Development AP × 100',C.teal,25);
 txt(s,'Interpretation','Monotonic constraint: nearly identical AP. Income bands: lower AP. MLP: fixed iteration limit.',68,552,1140,70,19,C.navy,true);
}
await chartPage('Shift and uncertainty change how evidence is read','Month-by-month holdout performance and score stability','13_drift_and_stability','Source: monthly_performance.csv; score_drift.csv; feature_drift.csv',['Only 12 holdout months, unknown borrower dependence. Review temporal instability and calibration drift.','Paired month-block bootstrap AP lift: A booster over A scorecard +0.0057; B versus A booster +0.0298. The intervals are exploratory.'],[source('monthly_performance.csv'),source('score_drift.csv'),source('paired_bootstrap.csv')]);
await chartPage('Geography belongs in descriptive monitoring only','Five broad regions, development outcome shares and Wilson intervals','19_region_monitoring','Source: region_monitoring.csv; no geographic model feature',['Regional differences represent aggregate historical composition. They cannot establish fairness or causal effects.','A more complete lawful fairness assessment, relevant target population and governance remain necessary.'],[source('region_monitoring.csv'),bench]);
{
 const s=page('Reproduction and release evidence','Independent working directory, original gzip through locked research pipeline','Source: full_reproduction_check.json; extension_validation.json; synthetic tests',['All original and extension scientific tables match exactly or within tolerance after runtime/serialization metadata exclusions. Raw input and staged digest verified.','The pinned direct dependencies were already installed. Hosted CI and clean dependency install remain unverified. Data rights require confirmation before publishing.'],[source('full_reproduction_check.json'),source('extension_validation.json'),'docs/validation_report.md']);
 kpi(s,62,158,365,'11 / 11','Synthetic tests','Pipeline and new metric / income checks.',C.teal);
 kpi(s,457,158,365,String(rep.matched_exact+rep.matched_tolerance_or_metadata),'Aggregate checks','48 exact, 11 numeric tolerance or metadata.',C.teal);
 kpi(s,852,158,366,'23','Original visualizations','15 original plus 8 extension charts.',C.teal);
 detail(s,65,390,1140,'Aggregate-only release candidate','Notebook, HTML, presentation, source, configurations, tests and aggregate CSV files. No loan rows, predictions, or private trained models.');
 detail(s,65,524,1140,'Validation boundary','No claim of production underwriting, external CI execution or a clean cross-platform install.',C.orange);
}
{
 const s=page('Conclusions and recommendations','A research benchmark ready for author review; deployment is a separate undertaking','Source: Atlas model card, validation report, notebook; references in speaker notes',['Discuss the trade-off between interpretable scorecards, small A-booster lift and policy-enriched B ranking.','Future work needs a verified decision-time snapshot and dated outcomes, representative lawful data, borrower grouping and robust temporal evaluation.','Do not recommend automated adverse actions or profit claims from this research.'],['docs/model_card.md','docs/validation_report.md',bench,dataset,'Lessmann et al. (2015), Benchmarking state-of-the-art classification algorithms for credit scoring. https://doi.org/10.1016/j.ejor.2015.05.030','Saito & Rehmsmeier (2015), Precision-recall plot is more informative than ROC plot on imbalanced data. https://doi.org/10.1371/journal.pone.0118432']);
 detail(s,64,167,1135,'1. Retain the interpretable comparator','The A scorecard and A boosting have close performance. Choose only after independent model validation.');
 detail(s,64,285,1135,'2. Verify the data timeline','Obtain a dated outcome and decision-time feature record. Group by borrower, test newer cohorts and monitor calibration.');
 detail(s,64,403,1135,'3. Validate policy and governance separately','Evaluate costs, recoveries, selection and lawful fairness. Establish ownership, independent review, deployment criteria and rollback.');
 txt(s,'Final line','Reproduce the evidence. Preserve the lock. Report limitations alongside the results.',65,554,1150,52,20,C.teal,true);
}
{
 const s=page('Reference guide for mastery','Core metrics and terms explained in the notebook appendix','Source: notebook mathematical appendix; Lessmann, Saito & Rehmsmeier',['AP, ROC-AUC, Gini, KS, Brier and ECE offer different performance views. Read scorecard bins and exact tables before interpreting individual metrics.','The notebook gives equations for WOE and points-to-double-odds, bootstrap, drift and proxy exposure.'],['Atlas research notebook, appendices',bench,dataset,'Lessmann et al. https://doi.org/10.1016/j.ejor.2015.05.030','Saito & Rehmsmeier https://doi.org/10.1371/journal.pone.0118432']);
 const rows=[['AP / PR','Average precision; precision–recall ranking for imbalanced outcomes'],['ROC-AUC / Gini / KS','Rank discrimination; Gini = 2 × AUC − 1; KS separates score distributions'],['Brier / ECE','Squared probability error and weighted calibration mismatch'],['WOE / IV / PDO','Weight of evidence, information value, points to double odds'],['F1 / MCC / PSI','Harmonic precision–recall, confusion association, population shift']];
 for(let i=0;i<rows.length;i++){const y=165+i*86;box(s,'Glossary row',64,y,1151,76,i%2===0?C.pale:C.white);txt(s,'Term',rows[i][0],81,y+17,358,55,18,C.navy,true);txt(s,'Definition',rows[i][1],450,y+17,740,55,17,C.gray)}
}
const candidate=path.join(out,'candidate.pptx');
const file=await PresentationFile.exportPptx(ppt);await file.save(candidate);
for (let i=0;i<ppt.slides.items.length;i++){const s=ppt.slides.items[i];const blob=await s.export({format:'png',scale:1});await fs.writeFile(path.join(out,'slide-'+String(i+1).padStart(2,'0')+'.png'),Buffer.from(await blob.arrayBuffer()))}
console.log('Exported '+ppt.slides.items.length+' slides: '+candidate);
