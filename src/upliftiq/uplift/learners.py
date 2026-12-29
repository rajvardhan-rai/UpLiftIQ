"""Causal uplift learners (S-, T-, X-learners, Causal Forest) and Propensity baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from econml.dml import CausalForestDML


def _make_classifier(
    seed: int = 42,
    n_estimators: int = 120,
    min_child_samples: int = 30,
    n_jobs: int = -1,
) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=min_child_samples,
        subsample_for_bin=50_000,
        n_jobs=n_jobs,
        random_state=seed,
        verbose=-1,
    )


def _make_regressor(
    seed: int = 42,
    n_estimators: int = 120,
    min_child_samples: int = 30,
    n_jobs: int = -1,
) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=min_child_samples,
        subsample_for_bin=50_000,
        n_jobs=n_jobs,
        random_state=seed,
        verbose=-1,
    )


def _adaptive_min_child(n_rows: int) -> int:
    return max(5, min(30, n_rows // 50))


def _adaptive_n_jobs(n_rows: int) -> int:
    # Single-threaded LightGBM avoids OpenMP futex overhead inside Docker/WSL2 on small/medium splits
    return 1 if n_rows < 25_000 else 4


def _predict_positive_prob(model: LGBMClassifier, X: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(X)
    if probs.shape[1] == 1:
        cls = int(model.classes_[0])
        return np.full(X.shape[0], float(cls), dtype=np.float64)
    return probs[:, 1].astype(np.float64)


class BaseUpliftLearner(ABC):
    name: str

    @abstractmethod
    def fit(self, X: np.ndarray, w: np.ndarray, y: np.ndarray) -> "BaseUpliftLearner":
        """Fit uplift model on covariates X, binary treatment w, and outcome y."""

    @abstractmethod
    def predict_uplift(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        """Predict individual treatment effect (CATE) in chunks to support 14M+ rows."""


class SLearner(BaseUpliftLearner):
    """Single-model S-Learner using treatment indicator as a feature."""

    def __init__(self, seed: int = 42, n_estimators: int = 120) -> None:
        self.name = "S-Learner"
        self.seed = seed
        self.n_estimators = n_estimators
        self.model: LGBMClassifier | LGBMRegressor | None = None
        self.is_binary = True

    def fit(self, X: np.ndarray, w: np.ndarray, y: np.ndarray) -> "SLearner":
        self.is_binary = bool(np.all((y == 0) | (y == 1)))
        mc = _adaptive_min_child(X.shape[0])
        nj = _adaptive_n_jobs(X.shape[0])
        Xw = np.column_stack([X, w.astype(np.float32)])
        if self.is_binary:
            self.model = _make_classifier(self.seed, self.n_estimators, min_child_samples=mc, n_jobs=nj)
        else:
            self.model = _make_regressor(self.seed, self.n_estimators, min_child_samples=mc, n_jobs=nj)
        self.model.fit(Xw, y)
        return self

    def predict_uplift(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        assert self.model is not None
        n = X.shape[0]
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xc = X[start:end]
            X1 = np.column_stack([Xc, np.ones(end - start, dtype=np.float32)])
            X0 = np.column_stack([Xc, np.zeros(end - start, dtype=np.float32)])
            if self.is_binary:
                p1 = _predict_positive_prob(self.model, X1)  # type: ignore[arg-type]
                p0 = _predict_positive_prob(self.model, X0)  # type: ignore[arg-type]
                out[start:end] = (p1 - p0).astype(np.float32)
            else:
                out[start:end] = (self.model.predict(X1) - self.model.predict(X0)).astype(np.float32)
        return out


class TLearner(BaseUpliftLearner):
    """Two-model T-Learner fitting separate outcome models for control and treatment."""

    def __init__(self, seed: int = 42, n_estimators: int = 120) -> None:
        self.name = "T-Learner"
        self.seed = seed
        self.n_estimators = n_estimators
        self.mu0: LGBMClassifier | LGBMRegressor | None = None
        self.mu1: LGBMClassifier | LGBMRegressor | None = None
        self.is_binary = True

    def fit(self, X: np.ndarray, w: np.ndarray, y: np.ndarray) -> "TLearner":
        self.is_binary = bool(np.all((y == 0) | (y == 1)))
        ctrl = w == 0
        trt = w == 1
        n_c = int(np.sum(ctrl))
        n_t = int(np.sum(trt))
        mc_c, mc_t = _adaptive_min_child(n_c), _adaptive_min_child(n_t)
        nj_c, nj_t = _adaptive_n_jobs(n_c), _adaptive_n_jobs(n_t)
        if self.is_binary:
            self.mu0 = _make_classifier(self.seed, self.n_estimators, min_child_samples=mc_c, n_jobs=nj_c).fit(X[ctrl], y[ctrl])
            self.mu1 = _make_classifier(self.seed + 1, self.n_estimators, min_child_samples=mc_t, n_jobs=nj_t).fit(X[trt], y[trt])
        else:
            self.mu0 = _make_regressor(self.seed, self.n_estimators, min_child_samples=mc_c, n_jobs=nj_c).fit(X[ctrl], y[ctrl])
            self.mu1 = _make_regressor(self.seed + 1, self.n_estimators, min_child_samples=mc_t, n_jobs=nj_t).fit(X[trt], y[trt])
        return self

    def predict_uplift(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        assert self.mu0 is not None and self.mu1 is not None
        n = X.shape[0]
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xc = X[start:end]
            if self.is_binary:
                p1 = _predict_positive_prob(self.mu1, Xc)  # type: ignore[arg-type]
                p0 = _predict_positive_prob(self.mu0, Xc)  # type: ignore[arg-type]
                out[start:end] = (p1 - p0).astype(np.float32)
            else:
                out[start:end] = (self.mu1.predict(Xc) - self.mu0.predict(Xc)).astype(np.float32)
        return out


class XLearner(BaseUpliftLearner):
    """Kunzel et al. (2019) X-Learner with propensity-weighted imputed effect models."""

    def __init__(self, seed: int = 42, n_estimators: int = 120) -> None:
        self.name = "X-Learner"
        self.seed = seed
        self.n_estimators = n_estimators
        self.mu0: LGBMClassifier | LGBMRegressor | None = None
        self.mu1: LGBMClassifier | LGBMRegressor | None = None
        self.tau0: LGBMRegressor | None = None
        self.tau1: LGBMRegressor | None = None
        self.propensity_model: LGBMClassifier | None = None
        self.is_binary = True

    def fit(self, X: np.ndarray, w: np.ndarray, y: np.ndarray) -> "XLearner":
        self.is_binary = bool(np.all((y == 0) | (y == 1)))
        ctrl = w == 0
        trt = w == 1
        n_c = int(np.sum(ctrl))
        n_t = int(np.sum(trt))
        mc_c, mc_t = _adaptive_min_child(n_c), _adaptive_min_child(n_t)
        nj_c, nj_t = _adaptive_n_jobs(n_c), _adaptive_n_jobs(n_t)

        if self.is_binary:
            self.mu0 = _make_classifier(self.seed, self.n_estimators, min_child_samples=mc_c, n_jobs=nj_c).fit(X[ctrl], y[ctrl])
            self.mu1 = _make_classifier(self.seed + 1, self.n_estimators, min_child_samples=mc_t, n_jobs=nj_t).fit(X[trt], y[trt])
            mu0_on_trt = _predict_positive_prob(self.mu0, X[trt])
            mu1_on_ctrl = _predict_positive_prob(self.mu1, X[ctrl])
        else:
            self.mu0 = _make_regressor(self.seed, self.n_estimators, min_child_samples=mc_c, n_jobs=nj_c).fit(X[ctrl], y[ctrl])
            self.mu1 = _make_regressor(self.seed + 1, self.n_estimators, min_child_samples=mc_t, n_jobs=nj_t).fit(X[trt], y[trt])
            mu0_on_trt = self.mu0.predict(X[trt])
            mu1_on_ctrl = self.mu1.predict(X[ctrl])

        d1 = y[trt].astype(np.float64) - mu0_on_trt
        d0 = mu1_on_ctrl - y[ctrl].astype(np.float64)

        self.tau1 = _make_regressor(self.seed + 2, self.n_estimators, min_child_samples=mc_t, n_jobs=nj_t).fit(X[trt], d1)
        self.tau0 = _make_regressor(self.seed + 3, self.n_estimators, min_child_samples=mc_c, n_jobs=nj_c).fit(X[ctrl], d0)
        self.propensity_model = _make_classifier(
            self.seed + 4, 60, min_child_samples=_adaptive_min_child(X.shape[0]), n_jobs=_adaptive_n_jobs(X.shape[0])
        ).fit(X, w)
        return self

    def predict_uplift(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        assert self.tau0 is not None and self.tau1 is not None and self.propensity_model is not None
        n = X.shape[0]
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xc = X[start:end]
            e = np.clip(_predict_positive_prob(self.propensity_model, Xc), 0.05, 0.95)
            t0 = self.tau0.predict(Xc)
            t1 = self.tau1.predict(Xc)
            out[start:end] = (e * t0 + (1.0 - e) * t1).astype(np.float32)
        return out


class CausalForestUplift(BaseUpliftLearner):
    """EconML CausalForestDML wrapper with automatic stratified cap for 14M-row scalability."""

    def __init__(self, seed: int = 42, max_fit_rows: int = 80_000) -> None:
        self.name = "Causal Forest (EconML)"
        self.seed = seed
        self.max_fit_rows = max_fit_rows
        self.forest: CausalForestDML | None = None

    def fit(self, X: np.ndarray, w: np.ndarray, y: np.ndarray) -> "CausalForestUplift":
        n = X.shape[0]
        if n < 200 or np.unique(w).size < 2 or np.std(y) < 1e-12:
            raise ValueError("CausalForestDML requires >=200 rows and non-degenerate treatment/outcome variance.")
        if n > self.max_fit_rows:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(n, size=self.max_fit_rows, replace=False)
            X_fit, w_fit, y_fit = X[idx], w[idx], y[idx]
        else:
            X_fit, w_fit, y_fit = X, w, y

        mc = _adaptive_min_child(X_fit.shape[0])
        nj_forest = 1 if X_fit.shape[0] < 10_000 else 4
        # Use n_jobs=1 on nuisance LightGBM models to avoid nested OpenMP/joblib thrashing inside CausalForestDML
        self.forest = CausalForestDML(
            model_y=_make_regressor(self.seed, n_estimators=60, min_child_samples=mc, n_jobs=1),
            model_t=_make_classifier(self.seed + 1, n_estimators=60, min_child_samples=mc, n_jobs=1),
            discrete_treatment=True,
            n_estimators=100,
            min_samples_leaf=max(10, min(25, X_fit.shape[0] // 40)),
            max_depth=10,
            random_state=self.seed,
            n_jobs=nj_forest,
        )
        self.forest.fit(Y=y_fit.astype(np.float64), T=w_fit.astype(np.int32), X=X_fit.astype(np.float64))
        return self

    def predict_uplift(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        assert self.forest is not None
        n = X.shape[0]
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xc = X[start:end].astype(np.float64)
            out[start:end] = self.forest.effect(Xc).ravel().astype(np.float32)
        return out


class PropensityBaseline:
    """Traditional predictive propensity model ('who will convert?') without causal uplift."""

    def __init__(self, seed: int = 42, n_estimators: int = 120) -> None:
        self.model: LGBMClassifier | LGBMRegressor | None = None
        self.seed = seed
        self.n_estimators = n_estimators
        self.is_binary = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PropensityBaseline":
        self.is_binary = bool(np.all((y == 0) | (y == 1)))
        mc = _adaptive_min_child(X.shape[0])
        nj = _adaptive_n_jobs(X.shape[0])
        if self.is_binary:
            self.model = _make_classifier(self.seed, self.n_estimators, min_child_samples=mc, n_jobs=nj).fit(X, y)
        else:
            self.model = _make_regressor(self.seed, self.n_estimators, min_child_samples=mc, n_jobs=nj).fit(X, y)
        return self

    def predict_score(self, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        assert self.model is not None
        n = X.shape[0]
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xc = X[start:end]
            if self.is_binary:
                out[start:end] = _predict_positive_prob(self.model, Xc).astype(np.float32)  # type: ignore[arg-type]
            else:
                out[start:end] = self.model.predict(Xc).astype(np.float32)
        return out
