"""Fast, scalable bootstrap confidence intervals for experiment ATE."""

from __future__ import annotations

import numpy as np

from upliftiq.schemas import BootstrapCIResult


def bootstrap_ate_ci(
    y: np.ndarray,
    treatment: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    metric_name: str = "Raw ATE",
    baseline_control_mean: float | None = None,
) -> BootstrapCIResult:
    """Compute stratified percentile bootstrap confidence intervals for ATE and relative lift.

    Automatically uses:
    - Exact Binomial resampling when `y` is binary (0/1), which is mathematically identical
      to full row-level stratified bootstrap and scales to 14M+ rows in milliseconds.
    - Chunked vectorized stratified resampling for continuous outcomes up to 200,000 rows.
    - Bag of Little Bootstraps (BLB) for continuous outcomes exceeding 200,000 rows.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(treatment, dtype=np.int8)
    rng = np.random.default_rng(seed)

    y_c = y_arr[w_arr == 0]
    y_t = y_arr[w_arr == 1]
    n_c = int(y_c.size)
    n_t = int(y_t.size)
    if n_c == 0 or n_t == 0:
        raise ValueError("Both control and treatment arms must be non-empty.")

    mean_c = float(np.mean(y_c))
    mean_t = float(np.mean(y_t))
    estimate = mean_t - mean_c
    denom = baseline_control_mean if baseline_control_mean is not None else mean_c
    denom_safe = denom if abs(denom) > 1e-12 else 1e-12

    is_binary = bool(np.all((y_arr == 0.0) | (y_arr == 1.0)))

    if is_binary:
        p_c = min(max(mean_c, 0.0), 1.0)
        p_t = min(max(mean_t, 0.0), 1.0)
        boot_c = rng.binomial(n_c, p_c, size=n_bootstrap) / n_c
        boot_t = rng.binomial(n_t, p_t, size=n_bootstrap) / n_t
        boot_diffs = boot_t - boot_c
    elif n_c + n_t <= 200_000:
        # Chunked vectorized bootstrap to keep memory usage bounded
        boot_diffs = np.empty(n_bootstrap, dtype=np.float64)
        chunk = 100
        for start in range(0, n_bootstrap, chunk):
            b = min(chunk, n_bootstrap - start)
            idx_c = rng.integers(0, n_c, size=(b, n_c))
            idx_t = rng.integers(0, n_t, size=(b, n_t))
            boot_diffs[start : start + b] = np.mean(y_t[idx_t], axis=1) - np.mean(y_c[idx_c], axis=1)
    else:
        # Bag of Little Bootstraps (BLB) for large continuous datasets (e.g., 14M CUPED)
        sub_c = min(n_c, 25_000)
        sub_t = min(n_t, 25_000)
        n_subsets = 10
        iters_per_subset = max(1, n_bootstrap // n_subsets)
        diffs_list: list[np.ndarray] = []
        for _ in range(n_subsets):
            sc = rng.choice(y_c, size=sub_c, replace=False)
            st = rng.choice(y_t, size=sub_t, replace=False)
            # Multinomial weights scaled to full sample size n_c, n_t
            weights_c = rng.multinomial(n_c, np.full(sub_c, 1.0 / sub_c), size=iters_per_subset)
            weights_t = rng.multinomial(n_t, np.full(sub_t, 1.0 / sub_t), size=iters_per_subset)
            mc = (weights_c @ sc) / n_c
            mt = (weights_t @ st) / n_t
            diffs_list.append(mt - mc)
        boot_diffs = np.concatenate(diffs_list)[:n_bootstrap]

    alpha = 1.0 - confidence_level
    ci_lower = float(np.quantile(boot_diffs, alpha / 2.0))
    ci_upper = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))

    rel_lift_pct = float((estimate / denom_safe) * 100.0)
    rel_ci_lower_pct = float((ci_lower / denom_safe) * 100.0)
    rel_ci_upper_pct = float((ci_upper / denom_safe) * 100.0)
    is_sig = bool(ci_lower > 0.0 or ci_upper < 0.0)

    return BootstrapCIResult(
        metric_name=metric_name,
        estimate=float(estimate),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=float(confidence_level),
        n_bootstrap=int(n_bootstrap),
        relative_lift_pct=rel_lift_pct,
        relative_ci_lower_pct=rel_ci_lower_pct,
        relative_ci_upper_pct=rel_ci_upper_pct,
        is_statistically_significant=is_sig,
    )
