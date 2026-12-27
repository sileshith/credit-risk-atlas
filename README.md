# CreditRisk Atlas

**Historical consumer credit risk: interpretable scorecards, calibrated machine learning and temporal validation.**

[![Synthetic tests and release integrity](https://github.com/sileshith/credit-risk-atlas/actions/workflows/synthetic-tests.yml/badge.svg)](https://github.com/sileshith/credit-risk-atlas/actions/workflows/synthetic-tests.yml)

Independent applied data science research by Sileshi T. Hirpa. December 2026.

[Research notebook](notebooks/00_creditrisk_atlas_research.ipynb) · [Standalone research report](reports/public/CreditRisk_Atlas_Research_Report.html) · [Research protocol](configs/research_protocol.json) · [Feature registry](configs/feature_registry.csv) · [Validation report](docs/validation_report.md) · [Model card](docs/model_card.md)

[Walkthrough presentation (PowerPoint)](reports/public/presentation/CreditRisk_Atlas_Walkthrough.pptx) · [Benchmark extension](docs/benchmark_audit.md) · [Release checklist](docs/release_checklist.md)

## Executive summary

CreditRisk Atlas benchmarks historical charge-off risk among accepted, older-vintage, canonically resolved 36-month LendingClub loans. The experiment separates relatively conservative borrower information (Protocol A) from booked-loan terms and existing lender policy signals (Protocol B). It applies five chronological partitions, transparent weight-of-evidence scorecard binning, calibrated probability comparisons, limited-capacity screening, drift and uncertainty diagnostics. It is a retrospective research prototype, not a live lending decision system.

| Data and research design | Verified result |
|---|---:|
| Accepted records staged | 2,260,668 |
| Compressed staging size | 135.3 MB (65.55% smaller than the source gzip) |
| Study cohort | 454,535 |
| Locked later-vintage holdout | 211,405 |
| Observed holdout charge-offs | 31,069 (14.70%) |
| Fitted models / baselines | 10 |
| Original aggregate figures | 23 |
| Synthetic tests | 11 passed |

![Chronological cohort design](reports/public/figures/01_cohort_and_split.png)

## Results

Same holdout for all models. AP is average precision, ROC-AUC is discrimination, Brier is lower-is-better probabilistic error. Exact values: [holdout metrics](reports/public/tables/holdout_metrics.csv).

| Model | Protocol | AP | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| Constant baseline | A | .1470 | .5000 | .1258 |
| DTI-only rule | A | .1821 | .5704 | .1246 |
| Logistic | A | .2120 | .6340 | .1226 |
| WOE scorecard | A | .2125 | .6249 | .1231 |
| Random forest | A | .2163 | .6313 | .1227 |
| LightGBM | A | **.2182** | **.6358** | **.1224** |
| FICO-range rule | B | .1841 | .5989 | .1235 |
| Logistic | B | .2451 | .6734 | .1201 |
| WOE scorecard | B | .2444 | .6724 | .1203 |
| LightGBM | B | **.2480** | **.6763** | **.1201** |

![Holdout comparison](reports/public/figures/08_model_comparison.png)

- A boosting improves over the A scorecard by .0057 AP (exploratory paired month-block percentile interval [.0038, .0071]).
- B boosting improves over A boosting by .0298 AP, but includes lender policy information. This is conditional historical information value, not independent pre-decision performance.
- Under a frozen policy-validation threshold, A boosting flags 10.16% of holdout loans and captures 17.66% of observed charge-offs. B boosting flags 9.50% and captures 19.20%. This is descriptive, not a causal lending rule.
- Both boosting models underestimate aggregate holdout charge-off frequency. Stronger ranking is not sufficient probability calibration.

![Calibration and ordered risk bands](reports/public/figures/10_calibration_and_deciles.png)

![Data quality and associations](reports/public/figures/07_missingness_and_associations.png)

## Benchmark-inspired extension

The second review of Kaggle v68 and Claude's follow-up added eight original charts and ten aggregate diagnostic outputs without changing the original model lock. At the locked holdout's fixed 0.5 cutoff, the all-good baseline achieves 85.30% accuracy with zero charge-off recall. Frozen review thresholds provide a much more informative comparison.

![Income and purpose, development-only](reports/public/figures/17_income_purpose.png)

![Accuracy trap and frozen confusion matrices](reports/public/figures/20_confusion_matrices.png)

**Development-only challengers:** Fit on 111,877 train/tune loans, evaluate raw probabilities on the already-used 71,955-loan policy-validation window. No new challenger was evaluated on holdout.

| Challenger | AP | ROC-AUC | Gini |
|---|---:|---:|---:|
| Constant | .1322 | .5000 | .0000 |
| Matched LightGBM unconstrained | .2020 | .6376 | .2752 |
| Matched LightGBM monotonic | .2022 | .6375 | .2751 |
| Logistic, continuous income | .1980 | .6324 | .2648 |
| Logistic, income bands | .1931 | .6239 | .2478 |
| MLP 66×66, 10 epochs | .2009 | .6355 | .2710 |

The MLP reached its fixed iteration limit. Monotonic boosting has nearly identical AP to its matched unconstrained comparator. Banded income loses AP relative to continuous income. These post-hoc results neither select a new champion nor establish independent out-of-time superiority. Claude's separately reported cohort is not Atlas evidence. [Exact challenger results](reports/public/tables/development_challengers.csv).

![Development-only comparisons](reports/public/figures/22_development_challengers.png)

Five broad regions are described on development data only. Geography remains outside both model feature sets. Income-segment monitoring and regional comparisons are not fairness findings. Additional calibration metrics, confusion counts, grade principal exposure, label-vintage comparison and segment supports are in the notebook and aggregate files.

## Research structure

```text
credit-risk-atlas/
  configs/                  versioned cohort and feature protocols
  src/creditrisk/           cohort, features, scorecard, models, evaluation, EDA
  scripts/                 streaming gzip conversion and executed report builder
  notebooks/               full executed aggregate research notebook
  reports/public/          23 figures, aggregate tables, HTML, walkthrough PPTX
  docs/                    provenance, protocol, validation and references
  tests/                   synthetic staging and research checks
  .github/workflows/       synthetic-test workflow
  data/processed/           PRIVATE; ignored
  artifacts/private/        PRIVATE; ignored
  reports/audit/             PRIVATE; ignored
```

## Reproduce

Python 3.13.5 and pinned direct dependencies were used. A separate-directory repeat regenerated staging from the original gzip, then ran preparation, model training, evaluation, EDA, sensitivity, verification and the benchmark extension. Scientific results matched across all 59 compared aggregate tables: 48 exactly and 11 within 1e-12 relative/absolute tolerance or with expected runtime/serialization metadata changes. See [full reproduction evidence](reports/public/tables/full_reproduction_check.json). The raw-data rerun used the same installed environment. The linked GitHub Actions workflow independently installs the pinned direct dependencies, runs synthetic tests and checks release integrity without requiring private data. Its current status is shown by the CI badge above. This is separate from the full-source numerical reproduction.

To inspect the existing completed local run:

```bash
conda activate py313
make smoke
make verify
make report
jupyter lab notebooks/00_creditrisk_atlas_research.ipynb
```

The notebook is already executed against aggregate evidence and can be read without the raw archive. The standalone HTML contains embedded images and tables.

To rerun from the authorized raw archive, work in a **fresh copy** of the project without private staging, split or model-lock directories. Use a Python 3.13 environment and install pinned direct dependencies:

```bash
python -m pip install -r requirements-lock.txt
export CREDIT_RISK_DATA="/your/local/accepted_2007_to_2018Q4.csv.gz"
make reproduce
```

The raw checksum must match the configured archive. The strict staging hash gate also detects binary Parquet changes (including possible differences between environments). If it fails, stop and audit the source, schema, environment and values rather than changing the fingerprint merely to proceed. Existing split and model locks refuse replacement. For a repeated run from the exact already-staged file, copy the verified parquet and staging manifest into a fresh directory, then run `make prepare train evaluate eda sensitivity figures report verify` sequentially. Keep the original data private and unchanged.

**Research-only limitations:** The latest recorded issue month is an age proxy, not a verified archive observation date. Exact decision-time feature values and target horizon cannot be proved from the supplied archive. The cohort conditions on acceptance and resolution, and repeated-borrower overlap cannot be identified. No counterfactual reject inference, actual loss calculation, regulatory approval, fair-lending validation, or proprietary FICO score is claimed. The repository contains original implementation and aggregate results only. Obtain the dataset directly from its source and follow its applicable usage terms. No raw dataset redistribution is authorized by this project.

## References and attribution

The exploratory themes are adapted conceptually from [Janio Martinez Bachmann's Kaggle notebook](https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics). Figures and code are independently implemented. The archive is [Nathan George's LendingClub dataset v3](https://www.kaggle.com/datasets/wordsforthewise/lending-club). The study uses a different target and cohort from the reference notebook and makes no direct numerical superiority claim. Full literature and technical references appear in the research notebook.

## AI assistance

ChatGPT assisted with implementation, research synthesis, documentation, and figure design. Claude supplied a benchmark critique and conceptual challenger suggestions, independently implemented and tested here. All numerical findings derive from local computation and persisted aggregate outputs. The author is responsible for independent review of data meanings, source terms, code, assumptions and conclusions.
