"""Qini curves, AUUC, Qini coefficient, and uplift-by-decile evaluation."""

from __future__ import annotations

import numpy as np

from upliftiq.schemas import DecilePoint, UpliftModelMetrics


def compute_qini_and_auuc(
    y: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    model_name: str,
    train_seconds: float = 0.0,
    top_k_fraction: float = 0.20,
    n_curve_points: int = 100,
) -> UpliftModelMetrics:
    """Compute Qini curve, AUUC, Qini coefficient, and decile lift breakdown.

    Users are ranked descending by predicted uplift. At population fraction f,
    incremental conversions in treated units are estimated as:
        Q(k) = Y_t(k) - Y_c(k) * (N_t(k) / max(N_c(k), 1))
    normalized by total treated population N_t so AUUC and Qini are comparable across datasets.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(treatment, dtype=np.int8)
    s_arr = np.asarray(uplift_scores, dtype=np.float64)

    n = int(y_arr.size)
    if n == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    # Deterministic tie-breaking via stable mergesort on negated scores
    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    w_sorted = w_arr[order]
    s_sorted = s_arr[order]

    cum_n_t = np.cumsum(w_sorted == 1, dtype=np.float64)
    cum_n_c = np.cumsum(w_sorted == 0, dtype=np.float64)
    cum_y_t = np.cumsum(y_sorted * (w_sorted == 1), dtype=np.float64)
    cum_y_c = np.cumsum(y_sorted * (w_sorted == 0), dtype=np.float64)

    total_n_t = max(float(cum_n_t[-1]), 1.0)

    # Incremental conversions curve Q(k)
    safe_c = np.maximum(cum_n_c, 1.0)
    qini_raw = np.where(cum_n_c > 0, cum_y_t - cum_y_c * (cum_n_t / safe_c), cum_y_t)
    # Normalize Qini curve as incremental rate per total treated user (0 at start, overall ATE at 1.0)
    qini_norm = qini_raw / total_n_t

    # Prepend origin (0, 0)
    fractions_full = np.concatenate([[0.0], np.arange(1, n + 1, dtype=np.float64) / n])
    qini_full = np.concatenate([[0.0], qini_norm])
    end_qini = float(qini_full[-1])
    random_full = fractions_full * end_qini

    auuc = float(np.trapezoid(qini_full, fractions_full))
    auuc_random = float(np.trapezoid(random_full, fractions_full))
    qini_coefficient = float(auuc - auuc_random)

    # Top-k observed uplift in targeted slice
    k_idx = max(1, min(n, int(round(top_k_fraction * n))))
    nt_k = float(cum_n_t[k_idx - 1])
    nc_k = float(cum_n_c[k_idx - 1])
    yt_k = float(cum_y_t[k_idx - 1])
    yc_k = float(cum_y_c[k_idx - 1])
    top_k_uplift = (yt_k / max(nt_k, 1.0)) - (yc_k / max(nc_k, 1.0))

    # Downsample curve to n_curve_points for compact JSON & fast Plotly rendering
    sample_idx = np.unique(np.round(np.linspace(0, n, n_curve_points + 1)).astype(int))
    qini_fractions = [float(fractions_full[i]) for i in sample_idx]
    qini_values = [float(qini_full[i]) for i in sample_idx]
    qini_random_values = [float(random_full[i]) for i in sample_idx]

    # Decile table (10 equal-sized buckets from highest predicted uplift to lowest)
    decile_edges = np.linspace(0, n, 11, dtype=int)
    decile_table: list[DecilePoint] = []
    for d in range(10):
        lo, hi = int(decile_edges[d]), int(decile_edges[d + 1])
        if hi <= lo:
            continue
        yd = y_sorted[lo:hi]
        wd = w_sorted[lo:hi]
        sd = s_sorted[lo:hi]
        nt_d = int(np.sum(wd == 1))
        nc_d = int(np.sum(wd == 0))
        trt_rate = float(np.mean(yd[wd == 1])) if nt_d > 0 else 0.0
        ctrl_rate = float(np.mean(yd[wd == 0])) if nc_d > 0 else 0.0
        decile_table.append(
            DecilePoint(
                decile=d + 1,
                fraction=float(hi / n),
                n_users=int(hi - lo),
                n_treated=nt_d,
                n_control=nc_d,
                treated_rate=trt_rate,
                control_rate=ctrl_rate,
                observed_uplift=trt_rate - ctrl_rate,
                predicted_uplift_mean=float(np.mean(sd)),
                cumulative_incremental_conversions=float(qini_raw[hi - 1]),
            )
        )

    return UpliftModelMetrics(
        model_name=model_name,
        auuc=auuc,
        qini_coefficient=qini_coefficient,
        top_k_observed_uplift=float(top_k_uplift),
        train_seconds=float(train_seconds),
        qini_fractions=qini_fractions,
        qini_values=qini_values,
        qini_random_values=qini_random_values,
        decile_table=decile_table,
    )
