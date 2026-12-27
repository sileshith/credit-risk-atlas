# CreditRisk Atlas: A Reproducible Consumer Credit-Risk Benchmark

**Master implementation brief and execution prompt**
Prepared for Sileshi T. Hirpa | December 26, 2026

## 1. Purpose

Build an independent, research-quality consumer credit-risk benchmark using historical LendingClub loans. The primary deliverable is a probability-of-charge-off model evaluated on later loan-originations, supported by an interpretable scorecard, a strong tree-based challenger, calibrated risk estimates, retrospective portfolio analysis, and a documented model-validation workflow.

This is a research and portfolio demonstration, not a production underwriting system, a recreation of the FICO® Score, an investment recommendation, or a tool to make decisions about real applicants. Use historical data only. Do not claim regulatory compliance or fair-lending certification.

**Suggested repository:** `credit-risk-atlas`

**Suggested manuscript/report title:** *Temporal Validation of Interpretable Consumer Credit-Risk Models on LendingClub Loans*

**Primary business question:** Can an application-time model rank and calibrate the risk of charge-off for later-originated consumer loans better than simple score/rule baselines, while maintaining interpretable explanations and stable performance across loan vintages?

**Secondary question:** At matched retrospective screening rates, how do a traditional scorecard and a gradient-boosting model differ in their ranking of observed charge-offs and in calibration?

## 2. Benchmark audit

Source: Janio Martinez Bachmann, [Lending Club || Risk Analysis and Metrics](https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics), Kaggle, version 68 of 68, published August 21, 2018. Notebook page reviewed in Chrome on December 26, 2026. Its original input is now marked unavailable. Findings below are taken from its displayed cells and outputs; they were not independently rerun.

### What the reference does well

- Introduces how a peer-to-peer lending platform operates and connects risk modeling to lending outcomes.
- Examines distributions of requested, funded and investor-committed loan amounts, growth by issuance year, loan purpose, income bands, geography, loan grade, DTI, rate, employment and term.
- Identifies associations worth testing formally, including greater observed risk among longer-term loans and certain loan purposes, and higher interest rates among loans classified as bad.
- Shows its preprocessing and specifies a stratified random train/test split designed to preserve class proportions.
- Includes logistic regression and a TensorFlow network with two hidden layers of 15 and 5 nodes. The author explicitly recognizes the class imbalance and the unresolved-loan issue.

### Verified numerical evidence and limitations

| Item | Notebook displayed evidence | Implication |
|---|---:|---|
| Historical input | 887,379 rows, 74 columns | Useful demonstration at large tabular scale |
| Status Current | 601,779 (67.82% of observations, computed) | Most loans are unresolved at snapshot |
| Status Fully Paid | 207,723 | Resolved non-charge-off class |
| Status Charged Off | 45,248 | Resolved charge-off class |
| Positive proportion of original composite bad label | 7.59867% | Includes charge-offs, default, delinquency and grace period |
| Majority-class accuracy | 92.40133% | A trivial always-good classifier |
| Logistic-regression accuracy | 92.39954% (printed score 0.9239953571187091) | Approximately 0.00179 percentage points below majority baseline |
| Neural-network logged accuracy | Approximately 92.36–92.40% over 10 epochs | Accuracy alone is insufficient evidence of positive-class discrimination |
| Standard resolved status subset, illustrative only | 252,971 loans (computed as Fully Paid + Charged Off) | 45,248 / 252,971 = 17.89% observed charge-off share; not population PD |

The notebook's label definition is a particularly important issue. Its positive list contains Charged Off, Default, a legacy charged-off policy status, In Grace Period, Late (16–30 days), and Late (31–120 days). Every remaining status, including Current and Issued, becomes negative. This mixes distress with terminal loss and assigns uncertain future outcomes to the negative class. A current loan may still charge off later.

Reported logistic accuracy is directly verified from the displayed use of `accuracy_score(y_test, normal_ypred)`. Do not describe this as an independently reproduced benchmark or as evidence of zero ranking ability: accuracy at one threshold cannot establish whether scores discriminate. The notebook's displayed class proportions and accuracy are rounded for presentation.

Further methodological weaknesses to address:

1. Random stratification can mix earlier and later loan vintages, concealing temporal drift.
2. Similar marginal feature distributions do not establish redundancy or predictive irrelevance.
3. Loan status is a snapshot, not necessarily a fixed-horizon outcome. New vintages have less follow-up, so apparent recent improvements can reflect incomplete observation.
4. LendingClub grade and interest rate are not raw bureau credit scores. They reflect the platform's own prior risk and pricing judgments. Separate them from a pre-decision model.
5. Averages of nominal interest rate are not realized investor returns and do not establish profit or causal effects.
6. Descriptive geographic and income comparisons can reflect differences in sample composition, censoring and selection. They are not decision rules.
7. SMOTE is mentioned as a future development. Do not assume that it was implemented correctly or that it improved out-of-time ranking. Oversampling is optional in the new project, and must be placed inside training folds.
8. The feature list includes payment-plan status, which requires an availability audit. The raw table also includes payments, recoveries and other post-origination information. Enforce a time-aware feature allowlist regardless of these fields' apparent predictive value.
9. The notebook is Apache 2.0 licensed, but its source dataset is no longer available. The notebook license does not establish redistribution rights to a replacement dataset.

## 3. Data acquisition and stop gates

Candidate source: [All Lending Club loan data, Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club), commonly distributed as `accepted_2007_to_2018Q4.csv.gz` or its uncompressed CSV. A separate Kaggle notebook input listing ([source](https://www.kaggle.com/code/kwasiransom/lending-club-loan-data-statistical-analysis/input)) shows the accepted-file name. Confirm availability, exact vintage coverage, actual schema, collection/snapshot description, license and any use restrictions before training. Do not assume that this file is identical to the 2018 reference notebook's `loan.csv`.

Prefer the accepted-loan file. The rejected-application file, if included, does not have observed repayment outcomes and must not be treated as a sample of good or bad loans. Do not estimate population-wide lending risk or the outcome of rejected borrowers from accepted-only data.

Never fetch raw data from unverified mirrors. Do not add Kaggle credentials, identifiers, loan-level records, predictions on real customers, private filenames/paths, free text, or trained real-data artefacts to Git. Keep private `data/raw/`, `data/processed/`, `artifacts/private/` and local logs ignored. Publish aggregate outputs only after an explicit licensing and privacy audit. Do not scrape applicant details.

On first run, obtain a local data path from the user or a configuration environment variable. If raw data are absent, stop the real-data workflow with clear acquisition instructions. A synthetic test fixture may exercise pipeline mechanics; its output must remain separately labeled and never appear in real-data results.

Record in a machine-readable data manifest:

- Source URL, archive and exact filename, date acquired, applicable license/terms and source documentation.
- Raw SHA-256 checksum, size, input columns, data types, row count, duplicates, missingness, parse failures, issue-date range, loan-status taxonomy and snapshot/observation date if available.
- Status counts by origination vintage and term, including unresolved status counts.
- Data exclusion counts and reasons, unknown/malformed status handling, and exact final cohort counts.
- A stable schema version and feature provenance table.

**Gate D0:** Data identity, schema, legal provenance, cutoff logic and basic audit are documented. Do not run a model if the status definition or date parsing is ambiguous.

## 4. Target, population and timing

### Primary estimand

For accepted, sufficiently seasoned loans represented in the data, estimate the probability of observed charge-off rather than full repayment within the defined historical resolved-loan cohort. Label `y = 1` for canonical Charged Off and `y = 0` for canonical Fully Paid.

Exclude Current, Issued, In Grace Period, both Late categories, Default when not established as terminal, and unknown or ambiguous statuses. Treat legacy credit-policy statuses in a documented sensitivity analysis, not silently in the primary cohort. Report excluded counts by status, term and period. Do not treat unresolved loans as negative.

Where source metadata establishes a reliable observation end date, require an origination age sufficient for contractual term plus a pre-specified grace window, chosen with documented domain assumptions and sensitivity analyses. Audit how many sufficiently seasoned loans remain unresolved. If reliable snapshot metadata cannot be verified, use conservatively selected older resolved vintages, explicitly label the study retrospective and report selection/censoring limitations. Never invent a snapshot date.

Use only loan records with valid issue dates, allowed terms, and an admissible target. Retain loan IDs only locally for duplicate detection and partition integrity. Where a stable borrower identifier exists, check borrower overlap and use group-aware time splitting when feasible. If no borrower identifier is present, disclose that repeated-borrower contamination cannot be ruled out.

### Optional fixed-horizon extension

A true 12-month probability of default requires a documented definition of default and event timing plus complete follow-up (or a valid survival/censoring method). A final loan-status snapshot and a last-payment date do not, by themselves, identify the default event date. Implement fixed-horizon/survival modeling only if the dataset contains sufficiently reliable event histories. Otherwise mark this extension infeasible and do not present the main score as a 12-month PD.

### Prediction moment and leakage control

The principal decision moment is before a lending policy assigns final pricing or grade. Build two protocols:

- **Protocol A, primary:** Application-time variables available before the lender's own grade, subgrade, rate or funding decision. If a feature's timing cannot be verified, exclude it.
- **Protocol B, secondary:** A booked-loan risk model using verified origination-time terms, such as initial bureau-score range, grade/subgrade and pricing, only if they were present at the intended scoring time. This measures incremental value conditional on the historical policy; it is not an independent underwriting score.

Use `issue_d` for cohorting and splitting only. A date-derived credit-history age may use the issue date as a historical approximation if consistent with the intended decision moment, clearly documented. Treat the loan amount and term as requested terms only if their source definitions establish availability. Otherwise keep them in Protocol B.

Denylist post-origination fields irrespective of correlation: `loan_status`, `out_prncp`, `out_prncp_inv`, `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `last_credit_pull_d`, later FICO/credit scores, hardship, settlement, payment-plan and collection-event attributes unless independently verified as appropriate. Exclude name/email, IDs, URLs, exact geography, employer names, titles, descriptions and similar free-text fields from modeling. Keep geography out of the core score; any lawful, appropriately aggregated research-only stratification requires careful documentation.

Enforce a fail-closed feature registry with columns: raw name, transformed name, source definition, availability time, protocol, transformation, reason for inclusion/exclusion, missing-value behavior, and leakage risk.

**Gate D1:** Unit tests must fail if any banned, unknown or unverified feature enters training; a target or timestamp incorrectly enters the predictor matrix; or a post-event variable is computed in feature engineering.

## 5. Sampling and out-of-time validation

Sort by `issue_d`. Discover admissible yearly/monthly vintages from D0 and select complete chronological windows before inspecting final test outcomes. Do not hard-code year ranges without checking term seasoning and status availability.

Suggested development structure, adjusted to sample size:

- Early mature vintages: training and rolling-origin validation for tuning.
- A later mature window: separate calibration and policy-threshold validation (split further or use out-of-fold predictions).
- Latest eligible mature vintages: locked, untouched out-of-time holdout.

Predeclare exact date boundaries, row IDs hashed locally if needed, class counts for development only, and the data checksum in `split_manifest.json`. If class support is insufficient, revise the design before opening holdout results. No random split as the primary benchmark. A random stratified evaluation can be shown only as a secondary comparison, with the same feature family and clearly different purpose.

This is a retrospective origination-vintage evaluation unless historical snapshots establish that training outcomes were observable by the simulated scoring date. If real event times or historical as-of snapshots are available, enforce a label-availability embargo before each evaluation window. Without them, never call it a live or leakage-free point-in-time historical deployment simulation. Distinguish input timing control from retrospective outcome availability.

Preprocessing (imputation, clipping, category mapping, scaling, supervised binning, target encoding, feature selection and all resampling) must be fitted only on each training partition. Validate on natural class prevalence and never resample the validation or test population. Compare unweighted training with class weights if useful; calibrate probability predictions on a natural-prevalence calibration split. Optional SMOTE/SMOTENC must occur within training folds only and have a defensible feature representation.

Allow a seeded, documented representative development sample for speed. Final locked evaluation must use all admissible holdout loans unless resource constraints are reported. Log row counts and class proportions after every exclusion, sampling and transformation. Report whether training is full or sampled. Use deterministic seeds and record runtime, environment and resource profile.

**Gate D2:** Test disjoint partitions, ordered dates, label/feature separation, train-only transformation fitting, no duplicate row leakage and class support. No test-informed tuning, early stopping, weighting, binning or thresholds.

## 6. Exploratory analysis

Build the EDA from original code and analysis, retaining the reference notebook as historical inspiration rather than copying its layout or conclusions. Every chart must have a saved aggregate source table.

Required views:

1. Data audit and cohort attrition waterfall.
2. Status distribution and unresolved-loan share by issue vintage and contractual term.
3. Loan origination volume and exposure by month/year, with observation limitations annotated.
4. Observed charge-off rate by comparable mature vintage, term, purpose, DTI, credit history length, utilization and annual income bands. Include sample counts and suitable binomial confidence intervals.
5. Monotonic grade or bureau-score-bin benchmark, if available and defensible.
6. Data quality/missingness heatmap by vintage and selected features, with train/test drift comparisons deferred until the protocol is locked.
7. Feature distributions and a robust association analysis; avoid causal claims.
8. Segment-level historical charge-off performance with minimum group-size rules; mark sparse groups.

Use cohort-specific denominators. A 2018 loan and a 2010 loan are not equally observed. Use terms such as "observed charge-off among resolved loans," "risk ranking," and "retrospective screening" precisely.

## 7. Feature engineering and selection

Start with a small interpretable feature family whose timing and definitions are established. Candidate inputs may include:

- Annual income, DTI, revolving utilization and balances, verified credit-history age, credit inquiries, open and total accounts, prior delinquencies, public-record indicators, home-ownership category, loan purpose.
- Requested loan amount and requested term, when verified as application-time. Installment-to-income uses contractual installment and belongs only in the relevant protocol if that payment is already available.
- Debt burden, `loan_amnt / annual_inc`, `log1p(annual_inc)`, `log1p(revol_bal)`, account utilization and related ratios with explicit handling of zero or invalid denominators.
- Missingness indicators when useful, with drift checks and explanation of why missingness is informative rather than a source of leaked labels.

Use train-defined winsorization only where justified; document capped observations and alternatives. Do not delete missing rows indiscriminately. Distinguish zero events from unknown events. One-hot encode nominal categories with unknown-category handling. Verify extreme values and unit consistency. Use credit history age as months between valid dates. Do not invent applicant demographics or infer them from names or geography.

Run a compact variable-selection process:

1. Domain/time-availability filter and role of each field.
2. Missingness and non-varying features.
3. Train-only univariate discrimination, information value where appropriate, monotonicity and stability across development vintages.
4. Redundancy assessment using correlations and semantic relationships, not similarity of raw distributions alone.
5. Regularization, grouped permutation importance and ablation on validation only. Report stability of selected variables.
6. Lock feature definitions and protocol before final test.

Treat information value and importance as descriptive diagnostic evidence, not proof of causality or eligibility. For a scorecard, document monotonic binning and smoothing rules and avoid unstable rare-category estimates.

## 8. Model benchmark and scorecard

Use the exact same primary cohort, date windows and evaluation conventions for fair comparison. Keep Protocol A primary and Protocol B supplementary.

| Model | Purpose |
|---|---|
| Constant training prevalence | Probability baseline, majority classification reference |
| Single-variable verified initial bureau score or a defensible rule baseline | Strong simple ranking reference if available; otherwise state unavailability |
| L2 regularized logistic regression | Principal interpretable linear benchmark |
| WOE-binned logistic scorecard | Traditional credit scoring with transparent additive points |
| Random forest | Nonlinear tree ensemble comparison |
| LightGBM or XGBoost | Primary nonlinear challenger; select one implementation for a compact study |
| Small MLP, optional | Historical notebook-inspired neural-network comparison only after core results are complete |

Prioritize calibration and out-of-time stability before marginal model-complexity gains. Avoid unlimited tuning. Define a modest reproducible search space, seed and budget, rolling-origin splits, and primary selection metric (average precision or a documented alternative) before final holdout. Use validation-only early stopping for the booster.

Scorecard math: for binned variable j and bin b, choose one documented WOE convention, for example

`WOE_jb = ln[(G_jb / G) / (B_jb / B)]`

with train-only smoothing or bin merging for zeros. Here G denotes observed fully paid and B observed charged off. Logistic regression predicts bad outcome: `logit(p_bad) = beta_0 + sum(beta_j * WOE_j)`.

Use an optional generic points scale such as 600 points at 50:1 good-to-bad odds with points-to-double-odds (PDO) = 20. This is an illustrative, independently defined scale:

`factor = PDO / ln(2)`

`score = 600 + factor * ln[(1 - p_bad) / p_bad] - factor * ln(50)`.

Explain why higher score means lower predicted risk. Numerical clipping for probabilities at 0 or 1 must be documented. For a calibrated probability-to-score map, distinguish it from the additive raw logistic scorecard if calibration changes additivity. Test that score increases with good-to-bad odds and doubles according to PDO. Never call these points a FICO® Score or present them as a company credit product.

## 9. Evaluation and validation

Choose the positive class as charge-off. Store exact metrics in structured files for every model/protocol/split, with run IDs, denominator, event count, feature registry version, and artifact provenance.

### Ranking and calibration

- Average precision (AP): the principal candidate ranking metric under imbalance. Show event prevalence as the no-skill AP reference.
- ROC-AUC and Gini (2 * AUC - 1).
- KS statistic: maximum separation of the empirical score distributions of the two classes, or max(TPR - FPR) with consistently oriented predictions.
- Brier score, log loss, observed/predicted rate and reliability diagram with counts by bin.
- Lift and cumulative capture at preregistered score percentiles, including the top 5%, 10% and 20% by risk. Report the proportion flagged and exact tie handling.
- Discrimination and calibration by later vintage and term, with uncertainty where enough observations/events exist.
- On validation only, choose whether per-model sigmoid or isotonic calibration is useful. Fit on calibration data, not test. Save raw and calibrated estimates for comparison locally, with only aggregates public.

### Threshold behavior

Choose screening thresholds on validation only. For each model, report confusion matrix, precision, recall, specificity, false-positive and false-negative rates, flagged share and observed charge-off prevalence on holdout. Accuracy is secondary and always paired with a baseline.

For policy comparisons, use a predefined flagged fraction or screening capacity, such as a 10% upper-risk fraction, and select a fixed threshold on validation. Apply unchanged to test, where the flagged share may differ due to drift. For an equal-capacity descriptive holdout ranking comparison, identify that thresholds use test score ranks but no labels, and label it separately from a frozen policy evaluation.

### Statistical uncertainty and validity

Compute confidence intervals for key metrics and paired model differences. Prefer a time-aware bootstrap (e.g. issue-month blocks) when enough independent blocks exist; if not, clearly state the chosen uncertainty approximation and dependence limitations. Avoid overinterpreting a tiny point-estimate difference. Publish the seed, number of replicates, supported bins and exact estimand; suppress results for inadequately supported slices.

Compare temporal drift using population stability index (PSI) and appropriately chosen distribution distances, missingness changes, category drift, score-distribution drift, prevalence shifts and stability of model performance. Define bins on training. Treat conventional PSI thresholds as illustrative diagnostics, not universal validity standards.

### Portfolio decision analysis, explicitly retrospective

Apply a simple hypothetical screen to historical accepted loans and compare the distribution of observed outcomes among retained versus flagged loans. At matched screening capacity, show the observed default/charge-off capture, retained share, and exposure-weighted metrics.

If illustrating expected loss, use `EL_i = p_i * LGD_i * EAD_i`. Only call these LGD/EAD estimates if they have been separately modeled and validated. Otherwise label original loan principal as a scenario exposure proxy and LGD as an explicit scenario assumption, e.g. a grid of hypothetical values. An originating principal does not equal true exposure at default. Confirm target horizon consistency before calling any quantity expected loss. In the main resolved-cohort analysis, label the result scenario-weighted charge-off exposure, not accounting reserves, actual credit losses or loan profitability.

Show trade-offs across several assumptions with transparent units and formulas. Do not optimize against realized test outcomes. An accepted-only historical dataset cannot establish the counterfactual effects of rejecting loans, actual returns, or causal benefit of a new policy. No decisions about real borrowers or real investments are authorized.

**Gate M1:** Fit reproducible models, document feature/parameter selection and calibration. No final test results should be opened until methodology, thresholds and primary reporting slots are frozen.

## 10. Responsible modeling and model risk

- Model SHAP or permutation importance for the tree challenger on development data and a locked explanatory summary on holdout. For logistic regression, provide coefficient/odds-ratio interpretation with units, score contributions and limitations.
- Use grouped explanations for related features to reduce misleading importance fragmentation. Note that explanations describe model behavior, not causes of default.
- Run sensitivity tests: no policy-derived features; no loan-amount variables if timing unclear; alternative treatment of legacy statuses; different sufficiently seasoned cohort cutoffs; weighted versus unweighted; random split versus temporal split as a methodological comparison; and exclusion of high-missingness variables.
- Leakage audits: shuffled-label negative control, single-variable ranking, availability denylist test, duplicate/borrower overlap audit, and a deliberately prohibited synthetic leakage fixture to ensure that code rejects it. Never use a real post-outcome variable in the deployable modelling path.
- Report aggregate performance across supported term, vintage and other analytically relevant groups. Geographic and protected-class/proxy concerns should be documented. Do not infer protected categories or claim fairness if protected-group information is absent. A lawful, properly designed fairness audit would require additional authorized data and expertise.
- Model card: intended use, out-of-scope use, training/evaluation period, accepted-only selection, target assumptions, performance, calibration, feature availability, cohort limitations, risk of drift, and monitoring/revalidation plan.
- No invented metrics, no misleading score names, no unverifiable data, no unstated policy assumptions.

**Gate M2:** All validation, leakage and reproducibility tests pass. Explicitly separate measured results from scenario inputs, unknowns and unavailable extensions.

## 11. Repository and implementation contract

Use Python as the primary language, with pandas/Polars and DuckDB or Arrow for efficient tabular ingestion and SQL audits; scikit-learn pipelines for preprocessing and logistic regression, LightGBM/XGBoost, pytest, matplotlib/seaborn/Plotly, and optionally Streamlit for an aggregate-only research dashboard. Use Parquet locally when it improves performance. A Spark or cloud implementation is an optional scalability extension, not a prerequisite.

Expected tree:

```
credit-risk-atlas/
  README.md
  LICENSE
  CITATION.cff
  pyproject.toml
  environment.lock
  .gitignore
  Makefile
  configs/
    baseline.yaml
    feature_registry.yaml
    evaluation.yaml
  data/
    README.md
  docs/
    benchmark_audit.md
    data_dictionary.md
    research_protocol.md
    model_card.md
    validation_report.md
    reproducibility.md
    assumptions_and_limitations.md
  src/creditrisk/
    __init__.py
    cli.py
    ingest.py
    audit.py
    cohort.py
    split.py
    features.py
    scorecard.py
    models.py
    calibration.py
    evaluate.py
    economics.py
    drift.py
    explain.py
    figures.py
    report.py
  tests/
    test_schema.py
    test_cohort.py
    test_time_split.py
    test_leakage.py
    test_features.py
    test_scorecard.py
    test_metrics.py
    test_artifact_safety.py
    fixtures/                 # synthetic tiny fixtures only
  notebooks/
    00_executive_report.ipynb
    01_eda.ipynb
    02_model_validation.ipynb
  reports/
    public/                   # verified aggregates, not rows/models
      figures/
      tables/
      executive_summary.html
      results.json
      run_manifest.json
    private/                  # gitignored
  .github/workflows/ci.yml
```

Implement installable modules and a CLI. Notebooks should consume package APIs and computed aggregate exports rather than contain independent copies of production logic. Pin dependencies according to tested compatibility. Avoid storing huge input, processed data, secrets or model artifacts in Git.

Illustrative command interface, to be implemented and verified:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q

# Set to the authorized local CSV or gzip file, never commit the local value.
export CREDIT_RISK_DATA="/absolute/path/to/accepted_2007_to_2018Q4.csv.gz"

creditrisk audit --data "$CREDIT_RISK_DATA" --config configs/baseline.yaml
creditrisk cohort --config configs/baseline.yaml
creditrisk split --config configs/baseline.yaml
creditrisk train --config configs/baseline.yaml
creditrisk validate --config configs/evaluation.yaml
creditrisk evaluate --config configs/evaluation.yaml --locked-test
creditrisk report --config configs/evaluation.yaml
creditrisk verify-publication --config configs/evaluation.yaml
```

Implement a single reproducible orchestration target (`make reproduce`) with an explicit real-data path and failure on any phase. Include `make smoke` which runs the same logic on a small strictly synthetic fixture and generates outputs in a separately labeled temporary directory. CI runs lint, unit tests, the synthetic smoke pipeline, and an aggregate artifact policy check. Never require raw real data to execute CI.

For resource-constrained execution, use chunked reading or selected columns, streamed data audits, and Parquet. Log processing time, memory where available, sampling choices, and errors. Full-data execution is gated by available resources. A partially completed run must be recorded as partial, never reported as a result.

## 12. Publication artifacts and storytelling

Build visuals from saved structured results, using coherent professional styling, accessible colors, readable axes, units and denominators.

| Visual | Why it matters |
|---|---|
| Cohort attrition and censoring by vintage | Shows the target and population are defensible |
| Origination timeline and split diagram | Makes out-of-time testing explicit |
| Event rates by mature segment, with intervals | Demonstrates exploratory analysis and support |
| PR and ROC curves with baselines | Shows minority-class discrimination |
| Calibration and score distributions | Reveals probability reliability and separation |
| Gains/lift and scorecard risk bands | Connects ranking to credit-risk interpretation |
| Fixed-threshold screening trade-offs | Shows screening capacity and recall |
| Drift and missingness dashboard | Tracks changing populations |
| Scorecard variable contributions and challenger importance | Provides explainability |
| Scenario sensitivity of exposure-weighted risk | Connects to financial modeling without claiming future profit |

Create a primary result table with model, protocol, split, n, events, prevalence, AP, ROC-AUC, Gini, KS, Brier, log loss, calibration summary, and top-risk capture. The README must render images through relative repository paths and show only verified, relevant figures, not placeholder images. Include a lightweight, accessible executive report and a presentation deck (approximately 8–10 slides) derived from the same result files: business question, data/label definition, temporal design, model comparison, risk ranking, calibration, policy illustration, limitations, and conclusion. Export charts at legible resolution and include alt text.

The README should start with a succinct executive summary, precise research question, key verified results, and a representative visual. It should explain setup, data access, reproduction, validation protocol, known limits, article/notebook attribution, and AI-assisted development disclosure if applicable. Avoid "coming soon" sections or claimed completion before validation. Work-in-progress phases belong to private development notes.

Publication safety: real-data rows, loan IDs, borrower-linked outputs, raw model dumps, credentials and private paths never appear in HTML, notebooks, git history, screenshots, logs, dashboard inputs, or exports. Inspect notebooks' cell outputs and metadata, case-level explanations, small-cell aggregate tables, file sizes and Git staged diff. Aggregate tables must allow independent metric traceability without exposing underlying records. Save the run manifest, config snapshot and hashes. Do not replace a failed benchmark with synthetic claims.

If publishing to GitHub, initialize a new repo only with user authorization, do not rewrite existing history, and do not force-push. Check the working tree, stage a reviewed safety-cleared aggregate-only release, run CI locally, inspect the rendered README and assets, and confirm remote result. Do not push without authorization.

## 13. Execution phases and completion gates

Follow this order. At the end of each phase, write a timestamped decision record and list evidence paths, test outcomes and blockers.

1. **Project charter:** confirm name, source, population, intended prediction moment, two protocols, timeline, metrics and scope.
2. **Data audit:** D0. No result if file missing, data provenance uncertain, or schema invalid.
3. **Protocol lock and data preparation:** D1–D2. Define mature cohort and temporal windows, produce cohort audit.
4. **EDA and feature registry:** original research figures and unit-tested transformations; baseline data summary.
5. **Benchmark implementation:** constant/rule baseline, regularized logistic, scorecard, random forest, selected booster; validation-only tuning.
6. **Calibration and policy specification:** select calibration, metrics, fixed thresholds, screening assumptions and CIs; freeze candidate artifacts before holdout.
7. **Final evaluation:** open locked test once, compare results using predeclared rules, sensitivity and drift analyses; M1–M2. Report failures and limitations without cherry-picking.
8. **Evidence publication:** generated aggregate results, report, notebook, README, visuals, presentation deck and model card.
9. **Independent reproduction and release gate:** create a clean environment, run synthetic CI, verify real-data rerun from the authorized source, compare saved metrics within documented numerical tolerances, check data and publication safety, inspect every public output visually, and produce release checklist.
10. **Publish only when authorized:** verify links and files on the actual remote. Preserve commit history. Document exact published revision and independent run instructions.

No numerical performance target is guaranteed. Success is a rigorous, honest experiment that can distinguish signal from leakage and uncertainty, document how any result was obtained, and communicate the findings clearly.

## 14. Alignment to FICO Analytic Scientist I

The [Analytic Scientist I posting, requisition 32344, Novato, California](https://fico.wd1.myworkdayjobs.com/en-US/External/job/Novato-CA/Analytic-Scientist-I_32344-1) was reviewed on December 26, 2026. Its responsibilities closely align with this project.

| Role requirement | Evidence in this project |
|---|---|
| Evaluate historical-data suitability | D0 manifest, cohort audit, maturity/censoring analysis |
| Clean and analyze large real datasets | Auditable ingestion, schema validation, SQL summaries, missingness investigation |
| Identify patterns and create variables | EDA, DTI/ratio and credit history engineering, feature registry |
| Sampling and performance definitions | Locked chronological protocol, target definition, AP/KS/Gini, calibration |
| Select variables and develop predictive models | Train-only selection, logistic, scorecard, random forest, boosting |
| Analytic investigations and business communication | Drift/segment analysis, scenario screening, executive summary and presentation |
| Thorough documentation and coding standards | Package, CLI, tests, lockfile, CI, model card, repeatable report generation |

Recommended resume language after the actual work is complete and verified:

> Built an independently implemented consumer credit-risk benchmark using historical LendingClub data, with origination-time feature controls, interpretable logistic scorecards, gradient-boosting challengers, and out-of-time evaluation of ranking, calibration and portfolio screening trade-offs.

Add dataset scale and measured metrics only when the public run manifest proves them. Never describe the project as developing or replicating FICO's proprietary scoring system.

## 15. Implementation priorities

**Must complete:** verified accepted-loan data and target; mature cohort; temporal split; constant and simple ranking baselines; logistic and WOE scorecard; one boosted-tree challenger; calibration; AP/ROC/KS/Gini and screening capacity analysis; honest limitations; tests and reproducible report.

**Should complete:** random forest; time-aware uncertainty; variable-selection and sensitivity analyses; drift/segment report; polished presentation.

**Only if justified:** MLP, fixed-horizon survival modeling, estimable LGD/EAD, advanced fairness auditing with authorized appropriate group data, cloud-scale Spark, or an interactive dashboard. Keep these secondary and do not let them delay the core benchmark.

## References

- Bachmann, J. M. (2018). [Lending Club || Risk Analysis and Metrics](https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics). Kaggle notebook, version 68. Reviewed December 26, 2026. Original dataset marked unavailable. Attribution is for methodology and observed output; no original code or charts are reproduced here.
- [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club). Candidate replacement source. Verify dataset access, license, cohort design and schema before use.
- [Lending Club Loan Data Statistical Analysis: Input](https://www.kaggle.com/code/kwasiransom/lending-club-loan-data-statistical-analysis/input). Corroborates the candidate accepted-file name, not dataset completeness or licensing.
- FICO. [Analytic Scientist I, requisition 32344](https://fico.wd1.myworkdayjobs.com/en-US/External/job/Novato-CA/Analytic-Scientist-I_32344-1). Reviewed December 26, 2026.
- For implementation, consult the installed-version official documentation of scikit-learn, the chosen gradient-boosting package, and pytest. Add explicit versions and relevant documentation links after the environment is pinned. Review independent sources on credit scoring, scorecard development, temporal validation, probability calibration and model risk. Do not invent citations or cite unavailable source documents.

## Handoff instruction

Treat this document as the master execution brief. Begin by auditing the actual source file and report D0 before committing to a cohort or publishing metrics. Do not fabricate results, infer missing statuses, accept unverified assumptions, or silently substitute a dataset. The project is complete only when the final publication is built from a traceable real-data run and its independent reproduction and presentation checks pass.

**Current state:** design and benchmark audit complete. No replacement dataset has been downloaded, inspected locally or modeled. No project repository has been created or published. All proposed models, outputs, paths and score scales are implementation choices to be verified during execution.
