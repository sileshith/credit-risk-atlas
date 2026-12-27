# Benchmark audit and independent extension

Reference: Janio Martinez Bachmann, *Lending Club || Risk Analysis and Metrics*, Kaggle v68 reviewed December 26, 2026. https://www.kaggle.com/code/janiobachmann/lending-club-risk-analysis-and-metrics

The benchmark offers an excellent visual survey of loan amounts, interest, purpose, geography, grade, terms and risk. Its reviewed data has 887,379 rows and 74 columns. Current loans constitute about 67.82% and the notebook's composite bad label about 7.60%. Its reported logistic accuracy is about 92.40%, effectively matching the majority-class accuracy. That label combines several delinquency states and treats unresolved current loans as good, so its performance should not be compared directly with Atlas. Atlas uses a different source version, target, vintage range, and 36-month resolved-only cohort.

Atlas adopts the analytical questions and develops independent chart code. Its figures add denominators, supported uncertainty intervals, origination-vintage outcome completeness, train-only correlations, calibration, rank capture, shift diagnostics and scenario sensitivity. Geography is excluded from both model protocols. The extension reports five development-only broad-region aggregates with minimum support. The main contribution is a stricter comparison design and reproducibility, not a claim that the numeric scores beat the original Kaggle notebook under identical data and labels.


## v1.1 extension

The reviewed v68 page reports logistic accuracy 0.9239953571187091, against a majority-class proportion near 0.9240133. Its neural network differs from the 66×66 proposal in the AI-assisted review of the course copy. The latter is treated as a new exploratory MLP, not an exact reimplementation. The 31,980-loan results reported in the AI-assisted critique are not Atlas results.

Atlas added a 36-month vintage label diagnostic, income × purpose with Wilson intervals and suppression, grade and originated-principal distributions, five-region development monitoring, income-group holdout calibration/screening summaries, cutoff-level confusion metrics, diagnostic calibration intercept/slope, ECE and Brier skill. The FICO-range midpoint rule was already a Protocol B comparator. A separate random-versus-temporal diagnostic remains development-only. Geography is never a model feature.

Matched development challengers fit on 111,877 loans (train+tune), score raw probabilities on 71,955 loans (reused policy window), and never score the locked holdout. AP values: constant .1322, unconstrained LightGBM .2020, monotonic LightGBM .2022, logistic continuous income .1980, logistic three bands .1931, 66×66 10-epoch MLP .2009 (iteration limit reached). No new champion or threshold was selected. See the exact aggregate CSV and monotonic constraint specification.

Attribution: the original Kaggle notebook is credited for analytical themes. All Atlas implementation and charts are independent, with no reproduced benchmark code. Dataset redistribution terms and the intended project code license must be reviewed by the author before public release.
