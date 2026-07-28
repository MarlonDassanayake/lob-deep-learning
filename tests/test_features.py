"""Feature correctness and — most importantly — causality."""

import numpy as np
import pytest

from lobdl.data.snapshots import SNAPSHOT_DTYPE
from lobdl.features import ENG_FEATURE_NAMES, compute_features
from lobdl.features.microstructure import TICK


def make_snaps(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    snaps = np.zeros(n, dtype=SNAPSHOT_DTYPE)
    mid = 185.0e9 + np.cumsum(rng.integers(-1, 2, size=n)) * TICK
    for i in range(n):
        snaps["ts"][i] = 1_700_000_000_000_000_000 + i * 1_000_000
        snaps["seq"][i] = i
        for lv in range(10):
            snaps["bid_px"][i, lv] = mid[i] - TICK * (lv + 1)
            snaps["ask_px"][i, lv] = mid[i] + TICK * (lv + 1)
        snaps["bid_sz"][i] = rng.integers(1, 500, size=10)
        snaps["ask_sz"][i] = rng.integers(1, 500, size=10)
    return snaps


def test_shapes_and_names():
    snaps = make_snaps(300)
    fs = compute_features(snaps)
    assert fs.grid.shape == (300, 40)
    assert fs.eng.shape == (300, len(ENG_FEATURE_NAMES))
    assert np.isfinite(fs.grid).all()
    assert np.isfinite(fs.eng).all()


def test_causality_future_perturbation():
    """Features at row t must not change when any row > t changes."""
    snaps = make_snaps(400, seed=1)
    fs_a = compute_features(snaps)

    snaps2 = snaps.copy()
    t = 250
    snaps2["bid_sz"][t + 1 :] = 9999            # violently perturb the future
    snaps2["ask_px"][t + 1 :] += 50 * int(TICK)
    fs_b = compute_features(snaps2)

    np.testing.assert_array_equal(fs_a.grid[: t + 1], fs_b.grid[: t + 1])
    np.testing.assert_array_equal(fs_a.eng[: t + 1], fs_b.eng[: t + 1])


def test_microprice_and_mid():
    snaps = make_snaps(5)
    bb, ba = 100.00e9, 100.02e9
    snaps["bid_px"][2, 0] = int(bb)
    snaps["ask_px"][2, 0] = int(ba)
    snaps["bid_sz"][2, 0] = 300
    snaps["ask_sz"][2, 0] = 100
    fs = compute_features(snaps)
    assert fs.mid[2] == pytest.approx((bb + ba) / 2)
    # microprice = (bb*ask_sz + ba*bid_sz)/(bid_sz+ask_sz), weighted TOWARD the
    # heavier side's opposite quote: bid-heavy book -> microprice above mid.
    micro = (bb * 100 + ba * 300) / 400
    expected_off = (micro - fs.mid[2]) / TICK
    j = ENG_FEATURE_NAMES.index("microprice_off_ticks")
    assert fs.eng[2, j] == pytest.approx(expected_off, rel=1e-5)
    # bid-heavy: positive imbalance
    j = ENG_FEATURE_NAMES.index("imb_l1")
    assert fs.eng[2, j] == pytest.approx((300 - 100) / 400)


def test_ofi_hand_example():
    """L1 OFI event contributions, Cont-Kukanov-Stoikov."""
    snaps = make_snaps(3, seed=2)
    # fix an explicit two-step book at L1
    for i, (bp, bs, ap, asz) in enumerate(
        [(100.00e9, 50, 100.02e9, 40), (100.01e9, 30, 100.02e9, 25), (100.01e9, 45, 100.03e9, 10)]
    ):
        snaps["bid_px"][i, 0] = int(bp)
        snaps["bid_sz"][i, 0] = bs
        snaps["ask_px"][i, 0] = int(ap)
        snaps["ask_sz"][i, 0] = asz
    fs = compute_features(snaps)
    # t=1: bid rose -> +30; ask unchanged -> (25-40) = -15; ofi = 30 - (-15) = 45
    # t=2: bid same -> (45-30)=15; ask rose (less aggressive) -> -25; ofi = 15 - (-25) = 40
    j = ENG_FEATURE_NAMES.index("ofi_l1_10")  # rolling sum over 10 >= all events
    # signed-log compression: sign(x)*log1p(|x|)
    assert fs.eng[1, j] == pytest.approx(np.log1p(45), rel=1e-5)
    assert fs.eng[2, j] == pytest.approx(np.log1p(45 + 40), rel=1e-5)


def test_grid_is_mid_relative():
    snaps = make_snaps(10, seed=3)
    fs = compute_features(snaps)
    # ask offsets positive, bid offsets negative, symmetric ladder in the fixture
    assert (fs.grid[:, 0:10] > 0).all()
    assert (fs.grid[:, 20:30] < 0).all()
