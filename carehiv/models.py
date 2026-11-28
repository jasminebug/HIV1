"""Base learners and the inner-CV calibration wrapper used by CARE-HIV."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def make_model(name: str, seed: int):
    if name == "LR":
        return LogisticRegression(C=1.0, solver="liblinear",
                                  max_iter=5000, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      max_features="sqrt", n_jobs=-1,
                                      random_state=seed)
    if name == "HGB":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              max_leaf_nodes=31,
                                              min_samples_leaf=10,
                                              l2_regularization=1.0,
                                              early_stopping=True,
                                              validation_fraction=0.15,
                                              random_state=seed)
    raise ValueError(name)


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class CalibratedEnsemble:
    """Inner-CV ensemble that yields matched uncalibrated and calibrated scores.

    The base learner is refitted on each of ``n_inner`` stratified inner folds.
    Out-of-fold scores on the training data are used to fit a Platt (sigmoid)
    and an isotonic calibration map; the test score is the mean of the inner
    models.  Uncalibrated and calibrated predictions therefore come from the
    identical ensemble, so any difference is attributable to calibration alone.
    """

    def __init__(self, name: str, seed: int, n_inner: int = 3):
        self.name = name
        self.seed = seed
        self.n_inner = n_inner

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        n_inner = min(self.n_inner, int(np.bincount(y).min()))
        n_inner = max(n_inner, 2)
        skf = StratifiedKFold(n_splits=n_inner, shuffle=True,
                              random_state=self.seed)
        oof = np.full(len(y), np.nan)
        self.models_ = []
        for k, (tr, va) in enumerate(skf.split(X, y)):
            m = make_model(self.name, self.seed + k)
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
            self.models_.append(m)
        self.oof_ = oof
        self.platt_ = LogisticRegression(solver="lbfgs", max_iter=1000)
        self.platt_.fit(_logit(oof).reshape(-1, 1), y)
        self.isotonic_ = IsotonicRegression(y_min=0.0, y_max=1.0,
                                            out_of_bounds="clip")
        self.isotonic_.fit(oof, y)
        return self

    def predict_raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)

    def predict_all(self, X):
        raw = self.predict_raw(X)
        platt = self.platt_.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        iso = self.isotonic_.predict(raw)
        return {"uncalibrated": raw, "platt": platt, "isotonic": iso}
