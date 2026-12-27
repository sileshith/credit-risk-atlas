PYTHON ?= python
export PYTHONPATH := src
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 2
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1
export MPLCONFIGDIR := $(CURDIR)/artifacts/private/mpl-cache

.PHONY: smoke stage prepare train evaluate eda sensitivity figures report verify reproduce
smoke:
	$(PYTHON) -m pytest -q
stage:
	@test -n "$(CREDIT_RISK_DATA)" || (echo "Set CREDIT_RISK_DATA to the accepted gzip"; exit 1)
	$(PYTHON) -m creditrisk.cli stage --source "$(CREDIT_RISK_DATA)"
prepare:
	$(PYTHON) -m creditrisk.cli prepare
train:
	$(PYTHON) -m creditrisk.cli train
evaluate:
	$(PYTHON) -m creditrisk.cli evaluate
eda:
	$(PYTHON) -m creditrisk.cli eda
sensitivity:
	$(PYTHON) -m creditrisk.cli sensitivity
figures:
	$(PYTHON) -m creditrisk.cli figures
report:
	$(PYTHON) -m creditrisk.cli report
verify:
	$(PYTHON) -m creditrisk.cli verify
# Run only from a fresh copy; sequential commands protect the model-lock gate.
reproduce:
	$(MAKE) smoke
	$(MAKE) stage
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) evaluate
	$(MAKE) eda
	$(MAKE) sensitivity
	$(MAKE) figures
	$(MAKE) extensions
	$(MAKE) extension-figures
	$(MAKE) report
	$(MAKE) verify

.PHONY: extensions extension-figures
extensions:
	@test -n "$(CREDIT_RISK_DATA)" || (echo "Set CREDIT_RISK_DATA to the accepted gzip"; exit 1)
	$(PYTHON) -m creditrisk.extensions --source "$(CREDIT_RISK_DATA)"
extension-figures:
	$(PYTHON) -m creditrisk.extension_figures
