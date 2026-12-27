import numpy as np
from creditrisk.extensions import (income_band,threshold_metrics,expected_calibration_error,
                                   calibration_diagnostics,MONOTONE)
def test_all_good_accuracy_trap():
    r=threshold_metrics([0,0,0,1],[.25]*4,.5)
    assert r['accuracy']==.75 and r['recall']==0 and r['f1']==0 and r['mcc']==0
    assert r['balanced_accuracy']==.5 and r['npv']==.75
def test_income_bands_cutpoints():
    assert list(income_band(np.log1p([100000,100001,200000,200001])))==['≤ $100k','$100k–$200k','$100k–$200k','> $200k']
def test_calibration_constant():
    y=[0,0,0,1];p=[.25]*4
    assert np.isclose(expected_calibration_error(y,p),0)
    r=calibration_diagnostics(y,p,.1875)
    assert r['diagnostic_calibration_slope'] is None and np.isclose(r['brier_skill_vs_frozen_constant'],0)
def test_monotone_no_geography():
    assert MONOTONE['log_income']==-1 and MONOTONE['dti']==1 and not {'region','addr_state','zip_code'}&MONOTONE.keys()
