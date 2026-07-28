"""Logistic-regression baseline (scikit-learn).

A fair baseline, not a strawman: it is trained on the SAME engineered
microstructure features (OFI, microprice, imbalances, returns, ...), at the
SAME anchor rows, with the SAME train-only standardisation and the SAME
walk-forward split as the deep model.  The only difference is the model
class: multinomial logistic regression on the current feature vector vs a
CNN-LSTM over a window of the past ``seq_len`` snapshots.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def train_baseline(
    eng: np.ndarray,
    labels: np.ndarray,
    train_anchors: np.ndarray,
    max_iter: int = 200,
    seed: int = 7,
) -> tuple[StandardScaler, LogisticRegression]:
    xs = eng[train_anchors]
    ys = labels[train_anchors]
    scaler = StandardScaler().fit(xs)
    clf = LogisticRegression(max_iter=max_iter, random_state=seed, n_jobs=-1)
    clf.fit(scaler.transform(xs), ys)
    return scaler, clf


def predict_baseline(
    scaler: StandardScaler,
    clf: LogisticRegression,
    eng: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    return clf.predict(scaler.transform(eng[anchors]))
