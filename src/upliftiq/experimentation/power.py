"""Statistical power and minimum sample-size calculator."""

from __future__ import annotations

import math
from scipy import stats

from upliftiq.schemas import PowerRequest, PowerResult


def calculate_power_and_sample_size(req: PowerRequest) -> PowerResult:
    """Compute required sample size per arm (and achieved power if current_total_n is provided).

    Uses the normal approximation for two-sample comparison of proportions
    with potentially unequal allocation ratio `treatment_ratio`.
    """
    p1 = req.baseline_rate
    mde_abs = p1 * req.mde_relative
    p2 = min(max(p1 + mde_abs, 1e-9), 1.0 - 1e-9)
    delta = abs(p2 - p1)
    if delta <= 0:
        raise ValueError("Effective MDE must be greater than zero.")

    r = req.treatment_ratio
    z_alpha = float(stats.norm.ppf(1.0 - req.alpha / 2.0))
    z_beta = float(stats.norm.ppf(req.power))

    p_bar = (1.0 - r) * p1 + r * p2
    se_null_factor = math.sqrt(p_bar * (1.0 - p_bar) * (1.0 / (1.0 - r) + 1.0 / r))
    se_alt_factor = math.sqrt((p1 * (1.0 - p1)) / (1.0 - r) + (p2 * (1.0 - p2)) / r)

    required_total_n = int(math.ceil(((z_alpha * se_null_factor + z_beta * se_alt_factor) / delta) ** 2))
    required_treatment_n = int(math.ceil(required_total_n * r))
    required_control_n = int(required_total_n - required_treatment_n)

    achieved_power: float | None = None
    if req.current_total_n is not None:
        n_curr = req.current_total_n
        se_null = se_null_factor / math.sqrt(n_curr)
        se_alt = se_alt_factor / math.sqrt(n_curr)
        # Two-sided power under the normal approximation
        z_crit = (delta - z_alpha * se_null) / max(se_alt, 1e-12)
        achieved_power = float(stats.norm.cdf(z_crit))

    return PowerResult(
        baseline_rate=float(p1),
        mde_absolute=float(mde_abs),
        mde_relative=float(req.mde_relative),
        alpha=float(req.alpha),
        target_power=float(req.power),
        treatment_ratio=float(r),
        required_control_n=required_control_n,
        required_treatment_n=required_treatment_n,
        required_total_n=required_total_n,
        current_total_n=req.current_total_n,
        achieved_power=achieved_power,
    )
