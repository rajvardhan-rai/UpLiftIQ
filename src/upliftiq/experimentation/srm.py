"""Sample-Ratio-Mismatch (SRM) diagnostic check."""

from __future__ import annotations

import numpy as np
from scipy import stats

from upliftiq.schemas import SRMResult


def check_srm(
    treatment: np.ndarray,
    expected_treatment_ratio: float = 0.5,
    alpha: float = 0.001,
) -> SRMResult:
    """Run a chi-square goodness-of-fit test for Sample-Ratio Mismatch (SRM).

    Industry standard uses a strict threshold (default alpha = 0.001) to avoid
    false positives while catching randomization or logging bugs.
    """
    if not (0.0 < expected_treatment_ratio < 1.0):
        raise ValueError("expected_treatment_ratio must be strictly between 0 and 1.")

    w = np.asarray(treatment, dtype=np.int8)
    n_total = int(w.size)
    if n_total == 0:
        raise ValueError("Treatment array cannot be empty.")

    observed_treatment = int(np.sum(w == 1))
    observed_control = int(np.sum(w == 0))
    if observed_treatment + observed_control != n_total:
        raise ValueError("Treatment column must be binary (0 or 1).")

    expected_treatment = n_total * expected_treatment_ratio
    expected_control = n_total * (1.0 - expected_treatment_ratio)

    chi2_stat, p_value = stats.chisquare(
        f_obs=[observed_control, observed_treatment],
        f_exp=[expected_control, expected_treatment],
    )
    observed_ratio = observed_treatment / n_total
    srm_detected = bool(p_value < alpha)

    if srm_detected:
        message = (
            f"SRM DETECTED: observed treatment share {observed_ratio:.4%} vs "
            f"expected {expected_treatment_ratio:.4%} (chi2={chi2_stat:.2f}, p={p_value:.2e} < {alpha}). "
            "Experiment randomization or telemetry may be biased."
        )
    else:
        message = (
            f"SRM PASSED: observed treatment share {observed_ratio:.4%} aligns with "
            f"expected {expected_treatment_ratio:.4%} (chi2={chi2_stat:.2f}, p={p_value:.4f} >= {alpha})."
        )

    return SRMResult(
        observed_control=observed_control,
        observed_treatment=observed_treatment,
        expected_treatment_ratio=float(expected_treatment_ratio),
        observed_treatment_ratio=float(observed_ratio),
        chi2_statistic=float(chi2_stat),
        p_value=float(p_value),
        alpha=float(alpha),
        srm_detected=srm_detected,
        message=message,
    )
