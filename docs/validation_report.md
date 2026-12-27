# Validation report

## Executed gates

- Streaming source staging: 2,260,668 accepted loan records. Full readback, exact checksums, zero duplicate loan listing IDs and zero recorded selected-field parse failures. The raw archive remains unchanged.
- Cohort: 455,791 age/term eligible, 454,535 canonical resolved. 1,256 noncanonical/legacy excluded. 36-month primary term.
- Five chronological non-overlapping partitions from January 2009 through June 2015. Individual holdout modeling decisions locked before evaluation. Staging exposed earlier source-level status aggregates, so this is not prospective preregistration.
- Private integrity: exact protocol, Parquet, split, ten serialized model, and holdout metric hashes verified.
- Synthetic tests: **7 passed**. Tests cover parsing, unrecognized footer failure, chronological boundary, domain handling, strict feature matrix, WOE/score-point algebra, known metrics, constant denominator, calibration and shift. The host had an unrelated installed pytest plugin with a missing dependency. Plugin autoload was disabled for tests.
- Independent directory repeat (same interpreter, exact staged Parquet): all five compared tables passed tolerance 1e-10 relative, 1e-12 absolute. Holdout metrics, bootstrap differences, rank capture and age sensitivity were numerically identical. Frozen threshold report maximum absolute difference 8.33e-17. See reports/public/tables/reproduction_check.json.
- Notebook: cells executed locally against aggregate tables using Python/IPython display capture, validated with nbformat and exported to embedded HTML. No separate Jupyter kernel execution, live paper deployment or external CI run is claimed.
- All 23 figures generated from saved aggregate outputs; segment charts use support thresholds. No case-level rows or private model files included in notebook/report.

## Empirical conclusions

The primary A booster improves AP from .1470 (constant) and .2125 (WOE) to .2182. The policy-enriched B booster reaches .2480, conditional on its richer features. Scorecard and boosters offer relatively close comparisons, with the scorecard's transparent bin/point decomposition. Calibration remains imperfect on the later cohort. Point-estimate differences and paired-bootstrap intervals are exploratory because only 12 holdout months and unknown borrower dependence are available.

## Remaining validation before any operational use

Author review, original source rights and dictionary, exact historical snapshot/event timeline, separate decision-time and label-time validation, borrower-level grouping, modern representative population, appropriate lawful fairness review, independent validation, verified deployment and financial assumptions. The supplied GitHub workflow is not remotely executed. The original-stage repeat did not restage the gzip. The later independent-directory full-source repeat did, as documented below. No fresh OS/dependency installation was confirmed. Do not characterize this completed research run as certified production underwriting.


## v1.1 validation extension

- Independent working-directory raw archive repeat exited successfully: synthetic checks, staging, preparation, training, evaluation, EDA, sensitivity, figures and hash verification.
- Original 49 aggregate tables: 40 exact, 9 within 1e-12 relative/absolute tolerance or expected runtime and lock-hash metadata changes. Full repeat including extensions: 59 aggregate tables, 48 exact, 11 within tolerance or metadata variation, zero mismatches. The same installed environment was used.
- Extensions independently re-derived original model predictions and verified primary AP, ROC-AUC, Brier and log loss and the frozen confusion counts. Development challengers never evaluated holdout. All 11 synthetic tests passed. See extension_validation.json and full_reproduction_check.json.
- Report contains 89 cells, including 54 locally executed aggregate display cells, and 23 figures. No private case-level outputs. The walkthrough presentation contains original aggregate figures and editable charts, with speaker notes and citations.

- Offline clean venv was created, but installing pinned NumPy with no network / offline wheel source failed. No fresh-environment success is claimed. PowerPoint package, geometry, chart workbook and artifact import checks passed; all 22 final slides were rendered and visually inspected. Native Microsoft PowerPoint was not separately opened. See the presentation validation summary.
