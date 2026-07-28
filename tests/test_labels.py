import numpy as np
import pytest

from lobdl.labels import DOWN, FLAT, UP, apply_threshold, calibrate_threshold, smoothed_returns


def test_smoothed_returns_hand_example():
    mid = np.array([100.0, 100.0, 101.0, 102.0, 103.0, 104.0])
    r, valid = smoothed_returns(mid, k=2, h=2)
    # t=1: m_minus = mean(100,100)=100; m_plus = mean(101,102)=101.5
    assert valid[1]
    assert r[1] == pytest.approx(1.5 / 100)
    # boundaries invalid: past window does not fit at t=0, future at the end
    assert not valid[0]
    assert not valid[len(mid) - 1]
    assert not valid[len(mid) - 2]  # h=2 needs two future rows


def test_labels_thresholding():
    r = np.array([0.5, -0.5, 0.0001, np.nan])
    lab = apply_threshold(r, alpha=0.001)
    assert lab[0] == UP and lab[1] == DOWN and lab[2] == FLAT and lab[3] == FLAT


def test_threshold_calibration_targets_flat_fraction():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1e-4, size=100_000)
    alpha = calibrate_threshold(r, target_flat=0.34)
    lab = apply_threshold(r, alpha)
    flat_frac = (lab == FLAT).mean()
    assert abs(flat_frac - 0.34) < 0.01


def test_labels_are_causal_in_past_window():
    """m_minus uses only rows <= t: changing rows > t+h leaves r(t) unchanged;
    changing rows in (t, t+h] changes only via the future window (by design)."""
    mid = np.linspace(100, 101, 50)
    r1, _ = smoothed_returns(mid, k=5, h=5)
    mid2 = mid.copy()
    t = 20
    mid2[t + 6 :] += 10.0  # beyond the future window of t
    r2, _ = smoothed_returns(mid2, k=5, h=5)
    assert r1[t] == pytest.approx(r2[t])
