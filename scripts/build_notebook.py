#!/usr/bin/env python3
"""Build a portable, executed aggregate-only research notebook and HTML report.

The notebook never reads private splits or models. Each code cell is executed
against the saved aggregate results using Python and IPython display objects.
An independent Jupyter kernel is optional for readers.
"""
from pathlib import Path
import argparse
import json
import base64
import nbformat as nbf
import pandas as pd
from nbconvert import HTMLExporter
from IPython.display import Image, Markdown
from textwrap import dedent

def build(root):
    root=Path(root).resolve()
    T=root/"reports/public/tables"
    metrics=pd.read_csv(T/"holdout_metrics.csv").set_index("model")
    scr=pd.read_csv(T/"holdout_frozen_screen.csv").set_index("model")
    split=json.loads((T/"split_design.json").read_text())
    ev=json.loads((T/"evaluation_summary.json").read_text())
    boot=pd.read_csv(T/"paired_bootstrap.csv")
    a,b=metrics.loc["A_boosting"],metrics.loc["B_boosting"]
    sa,sb=scr.loc["A_boosting"],scr.loc["B_boosting"]
    ap0=ev["holdout_prevalence"]
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(dedent(s).strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(dedent(s).strip()))
    def figure(n): code(f'figure("{n}")')
    def table(n,cols=None,query=None):
        code(f'table("{n}"'+(f', cols={cols!r}' if cols else '')+(f', query={query!r}' if query else '')+')')
    md(f"""
    # CreditRisk Atlas
    ## Historical consumer credit risk: interpretable scorecards, calibrated machine learning and temporal validation

    **Sileshi T. Hirpa | Independent applied data science research | December 2026**

    **Research status:** Completed retrospective benchmark on real accepted LendingClub loans. Research prototype only. Not an underwriting system, proprietary FICO score, causal policy evaluation, or verified point-in-time replay.

    ### Abstract

    Consumer credit portfolios require models that rank risk, estimate reliable probabilities, and remain interpretable across changing origination cohorts. This study uses the historical LendingClub accepted-loan archive (2007–2018 Q4) to compare a transparent weight-of-evidence logistic scorecard, conventional logistic regression, random forest and gradient boosting against simple baselines. The data pipeline streams {split['source_rows']:,} accepted loan records into compressed Parquet. A common 36-month, older-vintage, canonically resolved cohort contains {split['resolved_rows']:,} loans. Five successive origination windows separate training, tuning, probability calibration, policy validation and a locked holdout of {ev['holdout_rows']:,} loans. Two feature protocols distinguish conservative borrower credit attributes (A) from booked-loan terms and existing lender risk information (B). Average precision (AP) is the primary metric.

    On the later-vintage holdout, the constant baseline achieves AP {ap0:.4f}, Protocol A LightGBM achieves AP {a.ap:.4f} and ROC-AUC {a.roc_auc:.4f}, and the policy-enriched Protocol B LightGBM achieves AP {b.ap:.4f} and ROC-AUC {b.roc_auc:.4f}. Both underestimate observed charge-off frequency. The modest A-model difference and larger B-model gain support the importance of information scope and transparent validation. Unknown snapshot timing, accepted-only selection, resolved-only outcomes and missing borrower identifiers limit interpretation.

    **Keywords:** consumer credit risk, historical cohort, WOE, logistic regression, average precision, calibration, out-of-time validation, drift, scorecard.

    ### Reading guide

    1. [Introduction and literature](#1.-Introduction-and-literature)
    2. [Business problem, research questions and hypotheses](#2.-Business-problem,-research-questions-and-hypotheses)
    3. [Data lineage and research design](#3.-Data-lineage-and-research-design)
    4. [Exploratory data analysis](#4.-Exploratory-data-analysis)
    5. [Feature engineering and models](#5.-Feature-engineering-and-models)
    6. [Locked holdout results](#6.-Locked-holdout-results)
    7. [Model stability and decision analysis](#7.-Model-stability-and-decision-analysis)
    8. [Benchmark-inspired extension](#7.5-Benchmark-inspired-extension)
    9. [Conclusion and recommendations](#8.-Conclusion-and-recommendations)
    10. [Appendices: mathematics, terminology, reproduction and references](#Appendices)

    All plotted data and numerical tables are read from stored aggregate files. The companion source modules perform private preprocessing, model fitting, evaluation and figure generation. This notebook intentionally presents reproducible evidence without embedding borrower-level observations or model artifacts.
    """)
    code("""
    from pathlib import Path
    import json
    import pandas as pd
    from IPython.display import display, Image

    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "reports/public/tables/holdout_metrics.csv").is_file()), None)
    if ROOT is None:
        raise FileNotFoundError("Open this notebook from the CreditRisk Atlas project.")
    TABLES = ROOT / "reports/public/tables"
    FIGURES = ROOT / "reports/public/figures"
    pd.options.display.float_format = "{:,.4f}".format

    def table(name, cols=None, query=None):
        data = pd.read_csv(TABLES / (name + ".csv"))
        if query:
            data = data.query(query)
        if cols:
            data = data[cols]
        display(data.reset_index(drop=True))

    def figure(name):
        display(Image(filename=str(FIGURES / (name + ".png")), width=1000))

    def read_json(name):
        return json.loads((TABLES / (name + ".json")).read_text())

    display(pd.DataFrame({"measure": ["Staged accepted loans", "Eligible resolved loans", "Locked holdout loans",
                                     "Locked holdout charge-offs"],
                          "value": [read_json("split_design")["source_rows"], read_json("split_design")["resolved_rows"],
                                    read_json("evaluation_summary")["holdout_rows"],
                                    read_json("evaluation_summary")["holdout_events"]]}))
    """)
    md("""
    # 1. Introduction and literature

    ### 1.1 Industry context

    A consumer lending analyst must decide how to characterize repayment risk from information available at a defined decision point. A useful research benchmark therefore separates risk ranking from probability estimation and business actions. LendingClub's historical loans provide an observable, imperfect record of booked borrowers. Although the archive cannot identify the outcomes of applicants who were never funded, it supports comparison of classification methods among historical accepted, sufficiently old and resolved loans.

    Credit scoring has a long tradition of logistic models and transparent additive scorecards. Lessmann et al. [3] examine comparisons of classification algorithms in credit scoring, motivating a consistent evaluation framework rather than assuming one model dominates. Saito and Rehmsmeier [4] show why precision-recall analysis is especially informative for imbalanced binary outcomes. Niculescu-Mizil and Caruana [5] examine probability estimation and calibration across learning procedures. These ideas motivate our separation of discrimination, calibration, temporal validation and interpretable screening analysis. We use the term *charge-off risk* for a specific retrospective binary outcome, not a regulatory or fixed-horizon probability of default.

    ### 1.2 Benchmark review and research gap

    Bachmann's Kaggle notebook, *Lending Club || Risk Analysis and Metrics* [2], provided inspiration for the visual investigation: loan sizes, funding, customer characteristics, nominal interest rates, purpose, grade, terms and geographic descriptions. Its historical notebook version uses approximately 887,379 loans and reports a composite bad label near 7.6%, with several unresolved states grouped as good. Reported accuracy near 92.4% is close to the majority-class accuracy on that target. This is an important learning opportunity: accuracy can conceal weak minority-event discrimination, and unresolved loans cannot be assumed to have fully repaid.

    Atlas independently implements a different data version, outcome and vintage design, so it does **not** claim a numerical head-to-head victory. The improvement is methodological: streaming source audit, explicit cohort maturity proxy, conservative feature protocols, chronological separation, scorecard transparency, probability calibration, uncertainty and drift analysis, aggregate provenance, and an explicit decision boundary. Geography is excluded from both predictive protocols. The post-lock extension reports only five large development-region aggregates for descriptive monitoring. A formal fairness assessment still requires suitable lawful data and context.

    ### 1.3 Contribution

    - A traceable private preprocessing pipeline and versioned feature registry.
    - A retrospective, older-vintage resolved cohort with five chronological partitions.
    - A comparison of conservative borrower attributes versus booked-loan/policy information.
    - Transparent WOE binning and additive research points alongside modern ML models.
    - Original evidence-driven visualizations, capacity analysis, calibration, drift and sensitivity checks.
    """)
    md("""
    # 2. Business problem, research questions and hypotheses

    **Business problem.** Can an analyst identify relatively risky historical booked loans using a limited review capacity, while maintaining interpretable risk bands and quantifying how much rank performance depends on the lender's existing policy signals? A fixed review capacity is an illustrative screening exercise, not a recommendation to reject borrowers.

    | Research question | Operational hypothesis | Evidence planned |
    |---|---|---|
    | RQ1. Do borrower attributes rank charge-off risk beyond simple baselines? | H1: A fitted Protocol A model has AP greater than the constant baseline and DTI-only rule. | Holdout AP, ROC-AUC, Gini, KS and rank capture. |
    | RQ2. Does nonlinear modeling improve on an interpretable scorecard? | H2: A boosting has higher AP than A WOE scorecard. | Paired month-block bootstrap difference, Brier and interpretability. |
    | RQ3. What value is associated with added origination-policy fields? | H3: Protocol B boosting ranks risk better than Protocol A boosting on the same loans. | Matched holdout comparison. This is not causal attribution or independent underwriting value. |
    | RQ4. Do probabilities and capacity remain suitable on later vintages? | H4: Calibration error and review share can change out of time even when ranking is useful. | Reliability, O/E ratio, monthly drift, frozen thresholds and sensitivity. |

    The questions are research objectives rather than a prospective clinical-style preregistration. The configuration was fixed before the individual holdout model evaluation. Preliminary staging had already exposed source-level status aggregates. No new model was chosen or tuned in response to the holdout results.
    """)
    md("""
    # 3. Data lineage and research design

    ### 3.1 Provenance and lightweight staging

    Source: Nathan George's LendingClub accepted archive, Kaggle data version 3 [1]. The original accepted gzip was 392,582,231 bytes. The staged file contains 49 selected source-derived fields plus one provisional label, 135,260,867 bytes (65.55% smaller than the compressed input). Staging retained all statuses. Recognized non-loan records were excluded, loan IDs were checked for duplicates, and selected columns were parsed without recorded failures. SHA-256 fingerprints and a local staging manifest preserve lineage. The untouched original archive remains private. Rejected applications are out of scope because there are no observed repayment outcomes.

    The data card identifies the archive and its uploader's processing, but no original official dictionary spreadsheet or timestamped observation snapshot was supplied. Historical dictionary descriptions [6] and teaching-case discussion [7] corroborate semantic meaning and plausible origination availability. They cannot prove per-row availability at the exact date a loan decision was made. This limitation is fundamental.

    ### 3.2 Target and older-vintage cohort

    The primary estimand is the observed charge-off share and risk ranking **conditional on historical acceptance, the specified issue period, 36-month term and canonical resolved status**.

    - Positive event: `Charged Off`. Negative: `Fully Paid`.
    - Exclude unresolved, intermediate and legacy status labels rather than treating them as negative.
    - Restrict issue dates to January 2009 through June 2015, and contractual term to 36 months.
    - Use the latest recorded origination month (December 2018) as an age-reference proxy: 36 months plus a six-month margin. This is not the true archive observation date. Early charge-offs, late settlement and exact event dates are not available here.
    - Loan-level IDs are used for equality checks and tie resolution only. Borrower IDs are unavailable, so repeated borrowers cannot be separated reliably.

    The 60-month population is examined descriptively with a separate 66-month age proxy. Its vintage composition differs and the difference in charge-off share is not a causal term effect.
    """)
    figure("01_cohort_and_split")
    code("""
    design = read_json("split_design")
    split_table = pd.DataFrame.from_dict(design["splits"], orient="index")
    split_table.index.name = "partition"
    # The holdout event count comes from post-lock evaluation, not training.
    result = read_json("evaluation_summary")
    split_table.loc["holdout", ["events", "prevalence"]] = [
        result["holdout_events"], result["holdout_prevalence"]]
    display(split_table)
    """)
    md("""
    ### 3.3 Chronological split and leakage control

    Training uses 2009–2012, tuning uses January–June 2013, calibration uses July–December 2013, policy validation uses January–June 2014, and the holdout uses July 2014–June 2015. The training window has an inner 2012 validation split for candidate ranking. After tuning, train and tune are combined to fit each model. Calibration fits on the calibration set and is selected on the independent policy-validation set. A model lock records parameters, calibration choices, thresholds and artifact hashes before evaluation.

    All transformations that learn distributions or outcomes, including imputation, encoding, WOE and scaling, are fitted using development data only. Loan status, repayment amounts, recoveries, last payment information and update fields are excluded from model matrices. Dates are permitted solely for age calculation and cohort control. This design is an **origination-time split of retrospectively known labels**, not a replay of which outcomes were available at each training date. A verified as-of replay would also need an observation timeline and an embargo for unresolved labels.
    """)
    table("seasoned_term_comparison")
    md("""
    # 4. Exploratory data analysis

    The following figures are original, inspired by the question-led exploration in [2]. Each analysis declares its population. The broad source overview uses all accepted loans. Outcome-conditioned charts for borrower, purpose and policy variables use training, tuning, calibration and policy windows only. Full-source and holdout outcome aggregates were generated after the locked run. Small outcome cells are suppressed in segment charts (at least 100 observations and at least 10 events and 10 nonevents). Wilson intervals are descriptive and ignore repeated-borrower dependence.

    ### 4.1 Origination volume and outcome completeness
    """)
    figure("02_origination_and_censoring")
    md("""
    Historical issuance expanded rapidly. Newer 36- and 60-month vintages have a high unresolved/noncanonical share, as expected in a retrospective archive. Treating these accounts as fully paid would create differential outcome error by origination date. The decline in resolution is not a measure of increasing or decreasing credit risk.

    ### 4.2 Loan amounts and funding
    """)
    figure("03_loan_amounts")
    md("""
    Loan amounts concentrate in the middle nominal-dollar ranges. Listed principal and committed funding are closely aligned in the accepted population. Annual aggregate issuance grows sharply, so an observation-weighted random split would mix business eras. These amounts are origination amounts, not realized balances, total payments or profits.

    ### 4.3 Purpose, pricing and observed risk
    """)
    figure("04_purpose_and_pricing")
    table("purpose_pricing",["purpose","n","events","mean_nominal_rate","median_amount","observed_rate"])
    md("""
    Debt consolidation dominates the development sample and thus matters for portfolio composition. Some smaller purpose groups have larger observed charge-off shares and wider uncertainty intervals. The price chart illustrates how nominal interest rates co-vary with observed risk. Contractual rates embed the lender's existing pricing policy and are not actual investor returns. They are excluded from Protocol A.

    ### 4.4 Borrower credit and affordability
    """)
    figure("05_credit_risk_drivers")
    md("""
    Development risk rises across the displayed DTI bands (about 10.2% in the 0–10% band and 17.2% in the 30–40% band). Higher income and longer recorded credit history are associated with lower observed charge-off shares, while revolving utilization tends to move in the opposite direction. The high-utilization tail has less support. These are conditional descriptive associations, not causal effects or rules for individual lending.
    """)
    table("risk_by_dti_band")
    md("""
    ### 4.5 Existing grade and initial bureau-score range
    """)
    figure("06_grade_and_bureau_score")
    md("""
    The development grade gradient is strong: grade A has an observed charge-off share of about 5.6%, while G has about 29.4% with substantially greater uncertainty (126 observations). The midpoint of the initially recorded FICO range is likewise associated with a downward risk gradient. This is evidence that existing lender and bureau risk information matters. It is not evidence of independently replicating FICO or of the original availability of the grade before an acceptance decision.
    """)
    table("risk_by_grade")
    md("""
    ### 4.6 Missingness, redundancy and associations
    """)
    figure("07_missingness_and_associations")
    md("""
    Employment tenure shows a time-varying missingness pattern. Missing values are not silently converted to zero, except explicitly recorded employment shorter than one year is coded as zero years. Related credit account counts and their ratio can share information. Spearman correlation is rank-based and uses the train-plus-tune numeric features. Association is not equivalent to a causal importance measure. The sensitivity study later evaluates removing the derived ratio and employment tenure.
    """)
    table("train_feature_quality")
    md("""
    # 5. Feature engineering and models

    ### 5.1 Feature availability and semantic governance

    The full 151-column source schema is classified in `configs/feature_registry.csv`. A strict allowlist governs the final model input. The candidate protocol is deliberately conservative: dictionary evidence supports plausible timing, not verified timing. Excluded groups include outcomes, post-origination performance, ambiguous timing, privacy-sensitive identifiers and redundant fields. Protocol B deliberately adds accepted-contract policy characteristics. Comparison of B to A quantifies incremental historical information, not new value before the original lender's policy decision.

    | Protocol | Engineered predictors | Intended use |
    |---|---|---|
    | A (14) | 12 numeric plus home ownership and purpose | Conservative retrospective borrower-attribute ranking. |
    | B (21) | A plus initial FICO range midpoint, interest rate, log amount, loan/income, installment/monthly income, grade and verification status | Booked-loan risk benchmark conditional on existing lender policy and terms. |

    ### 5.2 Engineering and train-only transforms

    Income and revolving balances use log(1+x). Credit history duration uses the difference between the issue month and earliest credit-line month. Employment is parsed to 0–10 years. The open-to-total-account ratio, loan/income ratio and installment/monthly-income ratio require a positive denominator and invalid domains become missing. The FICO range midpoint reflects the supplied range, not an exact original FICO score. Date and loan identifiers never enter the model matrices.

    For standard classifiers, the numerical branch uses train-fitted median imputation, missing indicators and standardization, while the categorical branch uses missing handling and one-hot encoding with rare-category grouping. WOE scorecards learn up to five quantile bins, with monotonic pooling of prespecified risk-direction variables, smoothed event/non-event frequencies, and category/missing-bin handling. Unknown categories without learned support use neutral WOE. The class imbalance is retained without oversampling in the main benchmark, preserving the empirical rate.
    """)
    code("""
    registry = pd.read_csv(ROOT / "configs/feature_registry.csv")
    display(registry.loc[registry.final_role.isin(["A", "B"]),
              ["source_column", "final_role", "definition_review", "transformed_name",
               "availability_evidence"]].reset_index(drop=True))
    """)
    md("""
    ### 5.3 Model family and selection

    | Model | Rationale |
    |---|---|
    | A constant | Development event frequency, no discrimination or individual ranking. |
    | A DTI rule | One-variable fitted logistic regression, transparent affordability baseline. |
    | A/B logistic | L2-regularized logistic regression on engineered variables. |
    | A/B scorecard | WOE transformation plus logistic regression, additive generic research points. |
    | A random forest | Nonlinear ensemble comparator. |
    | A/B LightGBM | Gradient-boosted trees, compact candidates with deterministic CPU settings. |
    | B initial FICO-range rule | One-variable fitted logistic regression; not a proprietary FICO scoring model. |

    Candidate hyperparameters are deliberately bounded. Logistic regularization and LightGBM configuration are selected by mean AP over the 2012 inner and 2013H1 tuning windows. Singleton configurations have fixed parameters. After model refitting, raw probabilities, sigmoid and isotonic calibration are evaluated; the calibration method with best policy-window Brier loss is frozen. Thresholds target the 90th percentile of policy scores and remain fixed on holdout. Ties are included at threshold, so actual capacity is not guaranteed.
    """)
    table("tuning_log")
    table("calibration_selection")
    md("""
    # 6. Locked holdout results

    ### 6.1 Primary discrimination and probabilistic performance

    The following table uses the same 211,405 later-vintage resolved loans for all ten models. Average precision summarizes precision at successive recall increments and is the primary ranking measure. ROC-AUC, Gini and KS supplement ranking. Brier and log loss measure probability quality. Observed-to-expected (O/E) measures aggregate calibration. Context is essential: a constant always-negative classification would achieve accuracy of roughly 85.3% in this holdout while capturing no charge-offs.
    """)
    table("holdout_metrics",["model","calibration","ap","roc_auc","gini","ks","brier","log_loss","mean_predicted","observed_to_predicted"])
    figure("08_model_comparison")
    figure("09_pr_and_roc")
    md(f"""
    **H1 (supported descriptively):** A boosting achieves AP {a.ap:.4f} compared with the constant baseline {ap0:.4f} and the DTI-only rule {metrics.loc['A_dti_rule','ap']:.4f}. Ranking remains moderate rather than near-perfect.

    **H2 (supported in this run):** A boosting improves over A scorecard by {boot.iloc[0].ap_difference:.4f} AP. The practical gap is modest. Scorecard interpretability may justify retaining it as a challenger or research baseline.

    **H3 (supported conditionally):** B boosting improves over A boosting by {boot.iloc[1].ap_difference:.4f} AP. Existing credit-risk and contractual policy signals explain some additional predictive ranking. B cannot be interpreted as a fair comparison of solely pre-decision information.

    All outcomes are retrospective booked-loan outcomes. Neither model family should be regarded as a deployed or validated consumer credit score.
    """)
    md("""
    ### 6.2 Calibration and risk bands

    Reliability curves compare group mean predictions against observed rates. Deciles sort loans by risk and show whether the observed event rate declines across ordered score bands. The no-skill line is the holdout event prevalence, not a target calibration curve.
    """)
    figure("10_calibration_and_deciles")
    md(f"""
    Actual holdout prevalence is {ap0:.2%}, whereas mean A and B boosting estimates are {a.mean_predicted:.2%} and {b.mean_predicted:.2%}. O/E is {a.observed_to_predicted:.3f} and {b.observed_to_predicted:.3f}, respectively. The models underpredict aggregate historical charge-off frequency on this later cohort. Brier loss improves relative to the constant baseline, yet ranking improvement is not proof of satisfactory calibration. The isotonic selection for A logistic introduces tied scores, potentially changing AP and review capacity. No holdout-based recalibration is performed.
    """)
    table("risk_deciles",["model","risk_decile","n","events","observed","mean_predicted"],"model in ['A_scorecard','A_boosting','B_boosting']")
    md("""
    # 7. Model stability and decision analysis

    ### 7.1 Limited-capacity screening

    The rank-capture curves answer a descriptive question: among the highest-scored 5%, 10% and 20% of this holdout, what fraction of observed charge-offs is represented? A deterministic ID-derived tie key is independent of outcomes. Separately, the fixed probability cutoffs were selected in the policy window (nominal 10% review capacity) and applied unchanged. Neither result simulates the financial or causal effect of rejecting loans.
    """)
    figure("11_screening_tradeoffs")
    table("holdout_frozen_screen",["model","threshold","flagged_share","precision","recall","specificity","retained_observed_chargeoff_rate"])
    md(f"""
    A boosting flags {sa.flagged_share:.2%} and captures {sa.recall:.2%} of observed charge-offs with precision {sa.precision:.2%}. B boosting flags {sb.flagged_share:.2%} and captures {sb.recall:.2%} with precision {sb.precision:.2%}. A logistic flags {scr.loc['A_logistic','flagged_share']:.2%}, demonstrating that ties and shifted score distributions matter. The all-tied constant baseline flags all loans at its score threshold and has no retained-rate denominator. For a genuine review policy, eligible capacity, intervention costs, adverse-action obligations and fairness need separate validation. The project does not recommend individual approval or denial.

    ### 7.2 Interpretability and scorecard construction
    """)
    figure("12_explainability")
    table("A_scorecard_information_value")
    code("""
    bins = pd.read_csv(TABLES / "A_scorecard_supported_bins.csv")
    display(bins[bins.feature.isin(["log_income", "dti"])].reset_index(drop=True))
    display(pd.DataFrame([read_json("A_scorecard_points_offset")]))
    """)
    md("""
    Information value summarizes class-distribution separation in the development bins, and permutation importance measures the decrease in policy-window AP when one feature is permuted (three repeats). Both identify income as informative in this experiment. Their values depend on data, model choice and correlated predictors. The two analyses are complementary and do not establish causality. Generic scorecard points are computed from the raw additive logit. They are not FICO points, and post-calibrated risk does not necessarily retain additivity.

    ### 7.3 Temporal stability, drift and sensitivity
    """)
    figure("13_drift_and_stability")
    table("feature_drift")
    table("score_drift")
    md("""
    Purpose shows the largest reported train-to-holdout feature PSI (about 0.142), followed by DTI (about 0.093). A single PSI threshold should not be treated as a universal standard. Monitoring must include event prevalence, missingness, support, score distributions, calibration and performance. Monthly AP also varies with prevalence and cohort composition, so AP changes alone do not establish deterioration of the conditional model.
    """)
    table("development_sensitivity",["scenario","n","prevalence","ap","roc_auc","brier","mean_predicted"])
    code("""
    display(pd.DataFrame([read_json("negative_control")]))
    """)
    table("age_margin_sensitivity",["model","n","prevalence","ap","roc_auc","brier"],"model in ['A_scorecard','A_boosting','B_boosting']")
    md("""
    The development random-split run has AP about 0.1983 versus 0.1963 in the temporal run, but the samples differ. It is a diagnostic rather than proof of optimism. Class weighting barely changes AP here and increases uncalibrated Brier loss substantially, illustrating distortion of probability scale when class prevalence is reweighted. Removing the account ratio hardly changes AP, while removing employment tenure slightly reduces it. The shuffled-label control is close to, but not identical to, the tuning prevalence. A single shuffle is not a definitive leakage test. Extending the age margin by six months on the earlier portion of holdout retains 90,615 observations. Its lower baseline prevalence and changing composition mean that results are not directly equivalent.
    """)
    figure("14_uncertainty")
    table("paired_bootstrap")
    md("""
    Paired resampling preserves matched predictions from the same loans and draws issue-month blocks with replacement. Both reported differences are positive in the 100-replicate percentile intervals, but there are only twelve distinct holdout months. Repeated-borrower dependence is unresolved, and the interval method is exploratory. A bigger temporal sample, more replicates, multiple blocked folds and prospective data are needed for more defensible uncertainty estimates.

    ### 7.4 Illustrative exposure sensitivity

    To demonstrate the business distinction between ranking and exposure, we use origination principal as an explicitly crude proxy and vary hypothetical loss given default (LGD) over 25%, 50% and 75%. This is not exposure at default, accounting expected credit loss, return, profit or a real lending-policy benefit. It excludes recoveries, payment timing, selection response and cost of intervention.
    """)
    figure("15_scenario_exposure")
    table("scenario_exposure",["model","lgd_assumption","predicted_weighted_principal_proxy_retained","retained_loan_n"],"model in ['A_scorecard','A_boosting','B_boosting']")
    md("""
    ### 7.5 Benchmark-inspired extension

    A second review of Bachmann's Kaggle v68 and a separate AI-assisted critique motivated these additions. Neither the author's older dataset nor the independent 31,980-loan validation cohort reported in that critique is the Atlas holdout. We independently implemented the following analyses, using Atlas data and aggregate output files. The original split, feature protocols, model lock and decision thresholds remain unchanged.

    **Label diagnostic.** This comparison covers all source 36-month loans by vintage. The benchmark-inspired composite counts delinquency and charge-off as bad while its denominator includes unresolved loans. This is illustrative, not an exact recreation of the benchmark and not an estimate of future risk.
    """)
    figure("16_label_and_vintage")
    table("vintage_label_comparison")
    md("""
    **Further EDA.** Income bands are for description and a controlled feature ablation. Cross-cells require at least 200 loans and 10 events and non-events. Wilson confidence intervals are descriptive, not corrected for multiple comparisons. Grade reflects historical lender policy. Originated principal on charge-off loans is not measured loss. Regional aggregates apply only to development data and geography is never a model feature. These comparisons cannot establish fairness or causal effects.
    """)
    figure("17_income_purpose")
    table("income_purpose_risk")
    figure("18_grade_exposure")
    figure("19_region_monitoring")
    table("region_monitoring")
    md("""
    **Accuracy trap and calibration.** At a fixed 0.5 threshold, the constant baseline labels every holdout loan good and reaches 85.30% accuracy but zero recall. The frozen capacity-oriented cutoffs are meaningful for comparing screening behavior, not evidence that flagging causes lower losses. Extended confusion counts and previous AP, ROC-AUC, Brier and log loss were cross-checked against the lock. Post-hoc calibration intercept and slope are diagnostic fits only, never applied to the holdout.
    """)
    figure("20_confusion_matrices")
    table("extended_threshold_metrics",["model","rule","accuracy","f1","balanced_accuracy","mcc","precision","recall","specificity","npv"])
    figure("21_calibration_diagnostics")
    table("calibration_diagnostics")
    figure("23_income_monitoring")
    table("income_monitoring_holdout",["model","income_band","n","events","prevalence","mean_predicted","flagged_share","recall","fpr"])
    md("""
    **Development-only experiments.** The models below fit 111,877 train and tune loans and score the already-used January–June 2014 policy window (71,955 loans). Their raw predictions are neither calibrated nor used to select a new champion. The 66×66 MLP is an exploratory comparison suggested by the AI-assisted critique, not an exact reconstruction of Kaggle v68 (which describes a different network). It reached its fixed 10-epoch iteration limit. Monotonic constraints represent domain-informed hypotheses, not universal causal effects. Continuous income is retained in the original predictive pipeline. The FICO-range-only rule is an existing Atlas benchmark, not a proprietary FICO model.
    """)
    figure("22_development_challengers")
    table("development_challengers",["model","n","ap","roc_auc","gini","ks","brier","accuracy","status"])
    md("""
    The two matched LightGBM variants have nearly identical developmental AP (0.2020 unconstrained, 0.2022 constrained). Banded income reduces matched logistic AP from 0.1980 to 0.1931. The exploratory MLP achieves 0.2009 AP. These differences are descriptive on a reused developmental window and cannot justify changing locked models. A new independent temporal period would be required for confirmatory challenger assessment.

    **Reproduction.** A complete independent-directory repeat began with the original gzip archive, using the same installed direct dependencies. The repeat includes the original pipeline and all extensions. Exact table equality and numeric tolerance checks are recorded below. Runtime and lock serialization hashes can differ while scientific results agree. A clean dependency installation or hosted CI run has not been confirmed.
    """)
    code('display(pd.DataFrame([ {k:v for k,v in read_json("full_reproduction_check").items() if k in ["matched_exact","matched_tolerance_or_metadata","mismatches","numeric_rtol","numeric_atol","fresh_dependency_install","hosted_ci_run"]} ]))')
    md("""
    # 8. Conclusion and recommendations

    The empirical study supports relative risk ranking with both conventional and nonlinear methods. On a common chronological holdout, boosting improves average precision modestly over the transparent scorecard under A. B performs better in discrimination, but its richer information includes the lender's policy outputs. Later-vintage calibration is imperfect, so the models cannot be presented as reliable live PD estimates. The findings reinforce a practical credit analytics principle: validity depends on what information and outcomes were known, the evaluation population, and the business action considered.

    **Recommendations for a subsequent validation study**

    1. Obtain the original official data dictionary and a documented snapshot or dated repayment-event history. Define a fixed horizon and label availability, with temporal embargoes where necessary.
    2. Acquire a lawful, contemporary, representative decision-time dataset. Establish borrower-level deduplication, applicant selection and fair-lending evaluation with appropriate governance. Do not infer rejected applicant outcomes from booked loans.
    3. Preserve the WOE scorecard as an interpretable comparator. Test richer model families only with locked features, repeated temporal validation and independent calibration assessment.
    4. Evaluate actual review costs and cash flows using verified exposure at default and recoveries. Separate scoring, threshold policy, causal impact and operational oversight.
    5. Monitor source schema, missingness, PSI, score stability, calibration and outcome delays. Establish documented review triggers, model ownership, rollback procedures and out-of-time challenger runs. Require independent review before any real lending use.

    **Limitations:** no verified observation date or fixed-horizon default event timestamp, retrospective resolved-only selection, accepted-only sample, unknown repeated-borrower overlap, historical rather than contemporary economics, limited hyperparameter grid, limited block-bootstrap support, incomplete fairness evidence, original source terms not independently cleared for redistribution, and no actual policy deployment or profit measurement. Conclusions are conditional on these data and protocol.
    """)
    md(r"""
    # Appendices

    ## A. Mathematical reference and mastery

    ### A.1 Conditional risk, likelihood and logistic regression

    Define $Y=1$ for canonical charge-off, and $Y=0$ for fully paid. Let $S$ denote the study inclusion conditions. The modeled quantity is $p(x)=P(Y=1\mid X=x,S=1)$; it is not necessarily $P(\text{default within }12\text{ months}\mid X=x)$ for all applicants. A logistic model assumes $\log[p/(1-p)]=\beta_0+x^\top\beta$. The inverse link is $p=1/(1+e^{-z})$. The Bernoulli log-likelihood is $\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$. Regularized fitting balances negative log-likelihood against an L2 penalty on coefficients. For a one-unit feature increase with all other model features held fixed, the modeled odds multiplier is $e^{\beta_j}$, not a causal effect or probability difference.

    ### A.2 WOE, information value and monotonic binning

    For bin $j$, let $g_j$ and $b_j$ be non-event and event counts, and $G,B$ their respective totals. With $K$ observed bins and smoothing $\alpha=0.5$,
    $$q_{gj}=\frac{g_j+\alpha}{G+K\alpha},\quad q_{bj}=\frac{b_j+\alpha}{B+K\alpha},\quad W_j=\log(q_{gj}/q_{bj}).$$
    Positive WOE indicates relative non-event concentration. The information value
    $$IV=\sum_j(q_{gj}-q_{bj})W_j$$
    is a symmetric divergence for these distributions. It is a descriptive separation measure, not a guaranteed out-of-time predictor. The algorithm starts with quantile cutpoints and pools adjacent bad-rate violations for predeclared monotonic variables using pooled event counts. Transform all subsequent partitions with fitted cuts and mappings only. Missing bins are separate when observed, and unfamiliar unmapped categories are neutral.

    ### A.3 Generic odds-to-points score

    Let good-to-bad odds $O=(1-p)/p$ and $F=PDO/\log(2)$. At base odds $O_0=50$ and base points $S_0=600$,
    $$S=S_0+F\log(O/O_0)=S_0-F\log O_0-F\left(\beta_0+\sum_j\beta_j W_j\right).$$
    A doubling of good-to-bad odds raises the generic score by 20 points. Each bin contributes $-F\beta_jW_j$ and the constant offset contains the intercept. These conventions are chosen teaching parameters, not a reproduction of any proprietary score. The additive decomposition applies to raw model probabilities, not necessarily isotonic or sigmoid-calibrated probabilities.

    ### A.4 Ensembles and probability calibration

    Bagged random forests average independently randomized trees. Gradient boosting builds an additive sequence of weak learners to reduce a differentiable loss by fitting gradients (and, for second-order methods, curvature). Controlled leaf size and depth/leaf complexity help limit overfitting. A sigmoid recalibration maps a logit score to another logistic probability and isotonic calibration fits a nondecreasing piecewise mapping. The fit/selection distinction prevents choosing a mapping on the same observations used for final evaluation.

    ### A.5 Metrics

    | Statistic | Definition and interpretation |
    |---|---|
    | Precision | $TP/(TP+FP)$, event fraction among flagged records. |
    | Recall | $TP/(TP+FN)$, fraction of events captured. |
    | Specificity | $TN/(TN+FP)$, fraction of non-events retained. |
    | F1 | $2PR/(P+R)$, harmonic mean of precision and recall at a threshold. |
    | ROC-AUC | Probability that a random event receives a higher score than a random non-event, with half weight for ties. |
    | Gini | $2\,AUC-1$. |
    | KS | $\max_t[TPR(t)-FPR(t)]$ for the model's risk-score ROC ordering. |
    | AP | $\sum_k(R_k-R_{k-1})P_k$ across recall changes. Constant/no-skill AP equals prevalence. This differs from trapezoidal PR-AUC. |
    | Brier | $n^{-1}\sum_i(p_i-y_i)^2$, lower is better. |
    | Log loss | $-n^{-1}\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$, lower is better. |
    | O/E | $\sum y_i/\sum p_i$. Values above 1 indicate aggregate underprediction. |
    | Lift | Precision in a selected fraction divided by overall prevalence. |

    ### A.6 Drift, uncertainty and exposure

    With reference and comparison bin proportions $r_j,q_j$ (smoothed before division),
    $$PSI=\sum_j(q_j-r_j)\log(q_j/r_j).$$
    Reference bin definitions come from development. PSI is distribution shift, not model accuracy or proof of unfairness.

    A Wilson proportion interval with observed rate $\hat p$ and quantile $z$ has midpoint $(\hat p+z^2/(2n))/(1+z^2/n)$ and half-width $z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}/(1+z^2/n)$. For paired month-block bootstrap AP differences, sample the 12 months with replacement and evaluate both models on the same resampled blocks. The percentile limits are descriptive. Conditional independence of loans is not guaranteed.

    In credit-risk theory, a simplified expected-loss expression is $EL=PD\times EAD\times LGD$ for consistently defined horizons and exposures. Here, $\sum_i p_i\,A_i\,\ell$ is only a scenario proxy using origination principal $A_i$ and assumed LGD $\ell$. No verified EAD, recovery process or default horizon is available.
    """)
    md("""
    ## B. Abbreviations and vocabulary

    | Abbreviation | Meaning in this notebook |
    |---|---|
    | AP | Average precision |
    | AUC | Area under a curve |
    | Brier | Mean squared probabilistic prediction error |
    | CSV | Comma-separated values |
    | DTI | Debt-to-income ratio |
    | EAD | Exposure at default |
    | EDA | Exploratory data analysis |
    | EL | Expected loss |
    | FICO | Name associated with Fair Isaac Corporation and its proprietary credit scores; only a historical range field is used |
    | FN, FP, TN, TP | False negative, false positive, true negative, true positive |
    | FNR, FPR, TPR | False negative, false positive and true positive rates |
    | ECE | Expected calibration error, weighted absolute bin mismatch |
    | MCC | Matthews correlation coefficient, confusion-matrix association |
    | MLP | Multilayer perceptron |
    | NPV | Negative predictive value |
    | GBM / LightGBM | Gradient boosting machine / Light Gradient Boosting Machine |
    | Gini | Discrimination coefficient defined here as twice ROC-AUC minus one |
    | IV | Information value |
    | KS | Kolmogorov–Smirnov discrimination statistic |
    | LGD | Loss given default |
    | LR | Logistic regression |
    | ML | Machine learning |
    | O/E | Observed-to-expected event ratio |
    | OOT | Out-of-time evaluation by origination vintage |
    | PDO | Points to double the good-to-bad odds |
    | PD | Probability of default, with precisely defined population and horizon |
    | PR | Precision-recall |
    | PSI | Population stability index |
    | RF | Random forest |
    | ROC | Receiver operating characteristic |
    | SHA-256 | Secure Hash Algorithm (256-bit data fingerprint) |
    | WOE | Weight of evidence |
    | ZSTD | Zstandard compression |
    | Charge-off | Recorded terminal status used as the positive label; not a universal default definition |
    | Vintage | Period in which loans were originated |
    | Seasoning | Elapsed loan age; only approximated using vintage in this study |
    | Censoring | Outcome not observed over the intended follow-up period |
    | Calibration | Agreement of predicted probability with observed event frequency |
    | Reject inference | Estimating unobserved outcomes for declined applicants; not performed |

    ## B.1 Extended diagnostic mastery

    Balanced accuracy is the mean of sensitivity and specificity. F1 is the harmonic mean of positive-class precision and recall. MCC is (TP × TN − FP × FN) divided by the square root of the product (TP + FP)(TP + FN)(TN + FP)(TN + FN); the implementation returns zero if undefined. Expected calibration error is the sum of bin population weights times absolute observed-minus-predicted mean. Brier skill is one minus the Brier score divided by the frozen constant baseline's Brier score. These are complementary to AP and should not be substituted for a validated decision policy. Calibration regression intercept zero and slope one are ideal on the logit scale.

    ## C. Reproduction, validation and extension

    Project modules under `src/creditrisk/` contain the actual cohort, features, model, scorecard, evaluation, sensitivity and chart logic. `configs/research_protocol.json` fixes the windows, seeds, labels and screening assumptions. `configs/feature_registry.csv` is the complete source-role registry. The local private artifacts include source and split hashes, model lock and evaluation completion record. All display tables under `reports/public/tables/` contain aggregate evidence only. The figure-building script consumes these tables, and this notebook can be re-executed without the raw archive.

    Start from the repository root, install the pinned dependencies, acquire the specified accepted gzip locally, and run the staged commands in the README in a clean copy. Do not copy private rows or trained artifacts into a public release. For a mastery exercise, derive the scorecard offset and PDO identity, explain why a constant model has AP equal to prevalence, contrast an equal-capacity rank rule with a fixed probability cutoff, and design a prospective event-time cohort including delayed outcomes and borrower grouping. Extend this work only with a fresh locked evaluation plan.

    """)
    code("""
    reproduction_path = TABLES / "reproduction_check.json"
    if reproduction_path.is_file():
        check = read_json("reproduction_check")
        display(pd.DataFrame(check["passes"]))
        display(check["scope"])
    else:
        display("Independent-directory result comparison has not been supplied for this run.")
    """)
    md("""
    ## D. References

    1. George, N. (2019). *All Lending Club loan data*, version 3. Kaggle. [Dataset and data card](https://www.kaggle.com/datasets/wordsforthewise/lending-club). Accessed December 26, 2026.
    2. Bachmann, J. (2018). *Lending Club || Risk Analysis and Metrics*. Kaggle notebook, version 68 as reviewed. [Original benchmark](https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics). Accessed December 26, 2026. Visual research themes are acknowledged; Atlas uses independent code and charts.
    3. Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research, 247*(1), 124–136. [DOI](https://doi.org/10.1016/j.ejor.2015.05.030).
    4. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. [DOI](https://doi.org/10.1371/journal.pone.0118432).
    5. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning*. [DOI](https://doi.org/10.1145/1102351.1102430).
    6. *Lending Club Loan Data in R*, §5.2, reproduced historical data dictionary. [Source](https://triamus.github.io/project/lending-club-loan-data-in-r/). Accessed December 26, 2026. Secondary dictionary evidence only.
    7. Cohen, Guetta, Jiao, & Provost. *Data-Driven Investment Strategies for Peer-to-Peer Lending*. Teaching case, p. 8. [Case handout](https://daniel.guetta.com/files/cases/lc/lc_student_handout.pdf). Snapshot-time ambiguity.
    8. Scikit-learn contributors. *Probability calibration*, v1.7 documentation. [Documentation](https://scikit-learn.org/1.7/modules/calibration.html).
    9. George, N. *Preprocess Lending Club data*. [Dataset uploader's preparation repository](https://github.com/nateGeorge/preprocess_lending_club_data).

    **AI assistance disclosure:** ChatGPT assisted with implementation, research synthesis, documentation and chart design. The reported values are computed from the local archive using the supplied code and saved aggregate outputs. The author should independently review the data semantics, assumptions, code and research conclusions before presenting or publishing the work.
    """)
    nb=nbf.v4.new_notebook(cells=cells, metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.13.5"},"creditrisk":{"execution":"Aggregate reporting code executed locally using Python/IPython display capture; not a separate Jupyter kernel."}})
    # Execute every code cell, capturing its actual DataFrame and PNG outputs.
    # This avoids requiring local Jupyter networking and embeds the exact rendered data.
    import os
    import IPython.display as ipd
    previous=Path.cwd()
    previous_display=ipd.display
    ns={}
    try:
        os.chdir(root)
        n=0
        for cell in nb.cells:
            if cell.cell_type!="code": continue
            n+=1; outputs=[]
            def capture(*objects,**kwargs):
                for obj in objects:
                    if isinstance(obj,Image):
                        data=obj._repr_png_()
                        if isinstance(data,tuple):data=data[0]
                        outputs.append(nbf.v4.new_output("display_data",data={"image/png":data if isinstance(data,str) else base64.b64encode(data).decode(),"text/plain":"Aggregate figure"},metadata={"image/png":{"width":1000}}))
                    elif isinstance(obj,pd.DataFrame):
                        outputs.append(nbf.v4.new_output("display_data",data={"text/html":obj.to_html(index=True),"text/plain":obj.to_string()},metadata={}))
                    else:
                        outputs.append(nbf.v4.new_output("display_data",data={"text/plain":repr(obj)},metadata={}))
            ipd.display=capture;ns["display"]=capture
            exec(compile(cell.source,f"<notebook cell {n}>","exec"),ns,ns)
            cell.execution_count=n;cell.outputs=outputs
    finally:
        ipd.display=previous_display
        os.chdir(previous)
    nbf.validate(nb)
    dest=root/"notebooks/00_creditrisk_atlas_research.ipynb";dest.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,dest)
    export=HTMLExporter(template_name="lab")
    html,_=export.from_notebook_node(nb)
    hfile=root/"reports/public/CreditRisk_Atlas_Research_Report.html"
    hfile.write_text(html,encoding="utf-8")
    print(f"Executed {n} code cells, {len(nb.cells)} total cells. Notebook and HTML saved.")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default=Path(__file__).resolve().parents[1])
    build(parser.parse_args().root)
