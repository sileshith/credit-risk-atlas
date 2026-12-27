# Model card: CreditRisk Atlas historical research benchmark

**Intended use:** Offline, retrospective comparative research on LendingClub 36-month accepted, older-vintage, resolved loans. Educational demonstration of scorecards, statistical learning and model validation.

**Not intended for:** Individual eligibility, pricing, credit decisions, adverse-action notices, production PD models, regulatory model validation, accounting expected loss, or an imitation of FICO.

**Outcome:** Charged Off versus Fully Paid, conditional on inclusion. No event-time fixed-horizon PD. Exclude unresolved and legacy labels. Current outcomes are not assumed good.

**Features:** A has 14 borrower-attribute features of plausible origination availability. B has 21 including booked contract and lender policy variables. Source timing is supported by secondary dictionary definitions, not verified as-of records. The complete allowlist and source-role classifications are in configs/feature_registry.csv.

**Validation:** Five chronological issue windows; train and tune combined after tuning, calibration fit in separate window, calibration selection and candidate screening threshold in policy window. Lock before holdout evaluation. Private exact hashes verified. Holdout 211,405 with 31,069 events.

**Performance:** A LightGBM AP .2182, ROC-AUC .6358, Brier .1224. B LightGBM AP .2480, ROC-AUC .6763, Brier .1201. Constant AP .1470. A scorecard AP .2125. Both boosters underpredict the later cohort's aggregate outcome rate. See reports/public/tables/holdout_metrics.csv and holdout_frozen_screen.csv.

**Limitations and risk:** Acceptance selection, resolved-only selection, vintage effects, unknown observation snapshot, borrower overlap unknown, unverified original decision-time field availability, limited hyperparameter and temporal scope, lack of protected-class and fairness evidence. No causal economic or lending-policy claim.

**Monitoring proposal:** Monitor cohort definitions, source hashes, source changes, schema, missingness, PSI, score bins, outcomes after seasoning, calibration and O/E, ranking by comparable vintages and ethically governed subgroup diagnostics. Establish owners, incident response, independent review, and rollback if ever developed for deployment. This research is not suitable for deployment as-is.

**v1.1 extension:** Post-lock diagnostic metrics and aggregate monitoring do not modify any original fitted model or threshold. The new challengers are development-only, reported on a reused policy window. They are not approved models, and no new champion is selected.
