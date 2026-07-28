"""Smoothed mid-price direction labels (up / flat / down).

Following the DeepLOB-style smoothed labelling rule: compare the mean mid
over the *next* ``h`` events with the mean mid over the *past* ``k`` events
(both windows exclude nothing — past window includes ``t``):

    m_minus(t) = mean( mid[t-k+1 .. t] )
    m_plus(t)  = mean( mid[t+1 .. t+h] )
    r(t)       = (m_plus - m_minus) / m_minus

    label = UP if r > alpha, DOWN if r < -alpha, else FLAT.

Smoothing both sides suppresses bid-ask bounce / single-tick noise.  The
threshold ``alpha`` is calibrated ON THE TRAINING WINDOW ONLY (quantile of
|r| that yields a target flat fraction) and then applied unchanged to
validation and test — the rule itself never looks at test data.

Class ids: 0 = DOWN, 1 = FLAT, 2 = UP.
"""

from __future__ import annotations

import numpy as np

DOWN, FLAT, UP = 0, 1, 2
CLASS_NAMES = ["down", "flat", "up"]


def smoothed_returns(mid: np.ndarray, k: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (r, valid): r(t) as above; valid marks rows where both windows
    fit entirely inside the array (t >= k-1 and t + h <= N-1)."""
    n = len(mid)
    c = np.concatenate([[0.0], np.cumsum(mid, dtype=np.float64)])
    # past window mean over [t-k+1, t]
    m_minus = np.full(n, np.nan)
    idx = np.arange(k - 1, n)
    m_minus[idx] = (c[idx + 1] - c[idx + 1 - k]) / k
    # future window mean over [t+1, t+h]
    m_plus = np.full(n, np.nan)
    idx2 = np.arange(0, n - h)
    m_plus[idx2] = (c[idx2 + 1 + h] - c[idx2 + 1]) / h

    r = (m_plus - m_minus) / m_minus
    valid = ~np.isnan(r)
    return r, valid


def calibrate_threshold(r_train: np.ndarray, target_flat: float) -> float:
    """alpha such that approximately ``target_flat`` of TRAIN rows are flat."""
    r_train = r_train[np.isfinite(r_train)]
    if len(r_train) == 0:
        raise ValueError("no finite training returns to calibrate on")
    return float(np.quantile(np.abs(r_train), target_flat))


def apply_threshold(r: np.ndarray, alpha: float) -> np.ndarray:
    """Map smoothed returns to class ids (invalid rows get FLAT; mask them
    out with the ``valid`` array from ``smoothed_returns``)."""
    lab = np.full(len(r), FLAT, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        lab[r > alpha] = UP
        lab[r < -alpha] = DOWN
    return lab
