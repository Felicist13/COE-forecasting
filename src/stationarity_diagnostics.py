"""
Complete stationarity diagnostics: ACF plots + formal ADF/KPSS tests
"""

import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss


def plot_acf_diagnostics(series, label, lags=40, figsize=(15, 9)):
    
    fig, axes = plt.subplots(4, 1, figsize=figsize)
    
    # ACF
    plot_acf(series, lags=lags, ax=axes[0], title=f"ACF: {label}")
    axes[0].set_ylabel('Autocorrelation')
    plot_acf(np.diff(series), lags=lags, ax=axes[1], title=f"ACF First Difference: {label}")
    axes[1].set_ylabel('Autocorrelation')
    
    # PACF
    plot_pacf(series, lags=lags, ax=axes[2], title=f"PACF: {label}")
    axes[2].set_ylabel('Partial Autocorr')
    plot_pacf(np.diff(series), lags=lags, ax=axes[3], title=f"PACF First Difference: {label}")
    axes[3].set_ylabel('Partial Autocorr')
    axes[3].set_xlabel('Lag')
    
    plt.tight_layout()


def stationarity_test(series, label, reg, verbose=True):
    series = np.asarray(series, dtype=float)
    
    # ADF: H0 = unit root (non-stationary). Reject if p < 0.05 => stationary
    adf_stat, adf_p, adf_lags, _, adf_crit, _ = adfuller(
        series, regression= reg, autolag='AIC'
    )
    adf_reject = adf_p < 0.05
    
    # KPSS: H0 = stationary. Reject if p < 0.05 => non-stationary
    kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(
        series, regression= reg, nlags='auto'
    )
    kpss_reject = kpss_p < 0.05
    
    # Joint verdict
    if adf_reject and not kpss_reject:
        verdict = "✓ STATIONARY (both tests agree)"
    elif not adf_reject and kpss_reject:
        verdict = "✗ NON-STATIONARY (both tests agree)"
    else:
        verdict = "? AMBIGUOUS (tests conflict or weak evidence)"
    
    if verbose:
        print(f"--- {label} (n={len(series)}) ---")
        print(f"  ADF:  stat={adf_stat:8.4f}  p={adf_p:.4f}  "
              f"{'REJECT H0 (stationary)' if adf_reject else 'FAIL TO REJECT (unit root)'}")
        print(f"  KPSS: stat={kpss_stat:8.4f}  p={kpss_p:.4f}  "
              f"{'REJECT H0 (non-stationary)' if kpss_reject else 'FAIL TO REJECT (stationary)'}")
        print(f"  => {verdict}\n")