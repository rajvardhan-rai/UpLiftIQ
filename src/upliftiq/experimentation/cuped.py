"""CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction."""

from __future__ import annotations

import numpy as np
from scipy import stats

from upliftiq.schemas import CUPEDResult


def apply_cuped(
    y: np.ndarray,
    treatment: np.ndarray,
    covariates: np.ndarray,
    covariate_names: list[str],
) -> tuple[np.ndarray, CUPEDResult]:
    """Apply multi-covariate CUPED adjustment to experiment outcomes.

    Fits pooled OLS coefficients theta on centered pre-experiment covariates X
    to minimize variance of Y_cuped = Y - (X - mean(X)) @ theta.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(treatment, dtype=np.int8)
    x_arr = np.asarray(covariates, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)

    if x_arr.shape[0] != y_arr.shape[0] or w_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("y, treatment, and covariates must have the same number of rows.")
    if x_arr.shape[1] != len(covariate_names):
        raise ValueError("Number of covariate columns must match covariate_names length.")

    # Center covariates pooled across control + treatment (valid under randomization)
    x_mean = np.mean(x_arr, axis=0)
    x_centered = x_arr - x_mean
    y_centered = y_arr - np.mean(y_arr)

    # Ridge-stabilized least squares for pooled theta
    theta, _, _, _ = np.linalg.lstsq(x_centered, y_centered, rcond=None)
    y_cuped = y_arr - x_centered @ theta

    ctrl_mask = w_arr == 0
    trt_mask = w_arr == 1
    n_c = int(np.sum(ctrl_mask))
    n_t = int(np.sum(trt_mask))

    # Raw difference-in-means & Welch SE
    y_c = y_arr[ctrl_mask]
    y_t = y_arr[trt_mask]
    raw_ate = float(np.mean(y_t) - np.mean(y_c))
    raw_var_c = float(np.var(y_c, ddof=1))
    raw_var_t = float(np.var(y_t, ddof=1))
    raw_se = float(np.sqrt(raw_var_c / n_c + raw_var_t / n_t))
    _, p_raw = stats.ttest_ind(y_t, y_c, equal_var=False)
    if not np.isfinite(p_raw):
        p_raw = 1.0

    # CUPED difference-in-means & Welch SE
    yc_c = y_cuped[ctrl_mask]
    yc_t = y_cuped[trt_mask]
    cuped_ate = float(np.mean(yc_t) - np.mean(yc_c))
    cuped_var_c = float(np.var(yc_c, ddof=1))
    cuped_var_t = float(np.var(yc_t, ddof=1))
    cuped_se = float(np.sqrt(cuped_var_c / n_c + cuped_var_t / n_t))
    _, p_cuped = stats.ttest_ind(yc_t, yc_c, equal_var=False)
    if not np.isfinite(p_cuped):
        p_cuped = 1.0

    if raw_se > 0:
        var_red_pct = max(0.0, (1.0 - (cuped_se ** 2) / (raw_se ** 2)) * 100.0)
    else:
        var_red_pct = 0.0

    theta_map = {name: float(val) for name, val in zip(covariate_names, theta)}

    result = CUPEDResult(
        covariate_columns=covariate_names,
        theta=theta_map,
        raw_ate=raw_ate,
        cuped_ate=cuped_ate,
        raw_se=raw_se,
        cuped_se=cuped_se,
        variance_reduction_pct=float(var_red_pct),
        p_value_raw=float(p_raw),
        p_value_cuped=float(p_cuped),
    )
    return y_cuped, result
