"""Causal microstructure features from 10-level LOB snapshots.

Every feature at row ``t`` is a function of rows ``<= t`` only (past-only /
causal); this is asserted by ``tests/test_features.py`` by perturbing the
future and checking features at ``t`` are unchanged.

Two blocks are produced:

* ``grid``  (N, 40): the raw 10-level book, made stationary —
  prices as *signed tick offsets from the current mid* and sizes as
  ``log1p(size)``.  Column order (matches the C++ feature builder):
  ``[ask_px_off 0..9, ask_sz 0..9, bid_px_off 0..9, bid_sz 0..9]``.
* ``eng``   (N, E): engineered scalar features per event — spread,
  microprice offset, depth imbalances, order-flow imbalance (L1 and
  multi-level, rolling sums over several event horizons), short log
  returns of the mid, and event arrival spacing.

Prices are Databento 1e-9 fixed point; one Nasdaq tick = $0.01 = 1e7 units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICK = 1e7  # $0.01 in 1e-9 fixed point

OFI_WINDOWS = (10, 50, 100)
RET_WINDOWS = (10, 50, 100)

ENG_FEATURE_NAMES: list[str] = (
    ["spread_ticks", "microprice_off_ticks", "imb_l1", "imb_l10"]
    + [f"ofi_l1_{w}" for w in OFI_WINDOWS]
    + [f"mlofi_{w}" for w in OFI_WINDOWS]
    + [f"ret_{w}" for w in RET_WINDOWS]
    + ["log_dt"]
)


@dataclass
class FeatureSet:
    ts: np.ndarray     # (N,) u8  event timestamps (ns)
    mid: np.ndarray    # (N,) f8  raw mid price, 1e-9 fixed point units
    grid: np.ndarray   # (N, 40) f4
    eng: np.ndarray    # (N, E) f4
    eng_names: list[str]


def _rolling_sum_past(x: np.ndarray, w: int) -> np.ndarray:
    """Sum of x[t-w+1..t] (inclusive, past-only, partial at the start)."""
    c = np.cumsum(x, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def compute_features(snaps: np.ndarray) -> FeatureSet:
    n = len(snaps)
    bid_px = snaps["bid_px"].astype(np.float64)  # (N,10)
    ask_px = snaps["ask_px"].astype(np.float64)
    bid_sz = snaps["bid_sz"].astype(np.float64)
    ask_sz = snaps["ask_sz"].astype(np.float64)

    bb_px, ba_px = bid_px[:, 0], ask_px[:, 0]
    bb_sz, ba_sz = bid_sz[:, 0], ask_sz[:, 0]
    mid = (bb_px + ba_px) / 2.0

    # ---- grid: stationary raw book ----
    grid = np.empty((n, 40), dtype=np.float32)
    grid[:, 0:10] = (ask_px - mid[:, None]) / TICK
    grid[:, 10:20] = np.log1p(ask_sz)
    grid[:, 20:30] = (bid_px - mid[:, None]) / TICK
    grid[:, 30:40] = np.log1p(bid_sz)

    # ---- engineered scalars ----
    spread_ticks = (ba_px - bb_px) / TICK
    denom_l1 = bb_sz + ba_sz
    micro = (bb_px * ba_sz + ba_px * bb_sz) / np.where(denom_l1 > 0, denom_l1, 1.0)
    micro_off = (micro - mid) / TICK
    imb_l1 = (bb_sz - ba_sz) / np.where(denom_l1 > 0, denom_l1, 1.0)
    tb, ta = bid_sz.sum(axis=1), ask_sz.sum(axis=1)
    imb_l10 = (tb - ta) / np.where(tb + ta > 0, tb + ta, 1.0)

    # ---- order-flow imbalance ----
    # L1 OFI, Cont-Kukanov-Stoikov event contribution:
    #   bid side: +sz_t if best bid rose, (sz_t - sz_{t-1}) if unchanged, -sz_{t-1} if fell
    #   ask side symmetric; e_t = bid_contrib - ask_contrib.
    def _ofi_events(px_t, px_p, sz_t, sz_p, is_bid: bool) -> np.ndarray:
        up = px_t > px_p
        dn = px_t < px_p
        if not is_bid:
            up, dn = dn, up  # for asks, a *lower* price is more aggressive
        return np.where(up, sz_t, np.where(dn, -sz_p, sz_t - sz_p))

    ofi_l1 = np.zeros(n, dtype=np.float64)
    ofi_l1[1:] = _ofi_events(bb_px[1:], bb_px[:-1], bb_sz[1:], bb_sz[:-1], True) - _ofi_events(
        ba_px[1:], ba_px[:-1], ba_sz[1:], ba_sz[:-1], False
    )

    # Multi-level OFI: same rule applied per level index, summed over 10 levels.
    mlofi = np.zeros(n, dtype=np.float64)
    b_contrib = _ofi_events(bid_px[1:], bid_px[:-1], bid_sz[1:], bid_sz[:-1], True)
    a_contrib = _ofi_events(ask_px[1:], ask_px[:-1], ask_sz[1:], ask_sz[:-1], False)
    mlofi[1:] = (b_contrib - a_contrib).sum(axis=1)

    # scale-free normaliser: average L1 depth so far in the day would be ideal,
    # but must be causal & cheap — use log-signed compression instead.
    def _signed_log(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    ofi_cols = [_signed_log(_rolling_sum_past(ofi_l1, w)) for w in OFI_WINDOWS]
    mlofi_cols = [_signed_log(_rolling_sum_past(mlofi, w)) for w in OFI_WINDOWS]

    # ---- short mid returns (past-only), in ticks-per-mid units ----
    logmid = np.log(mid)
    ret_cols = []
    for w in RET_WINDOWS:
        r = np.zeros(n, dtype=np.float64)
        r[w:] = logmid[w:] - logmid[:-w]
        r[:w] = logmid[:w] - logmid[0]
        ret_cols.append(r * 1e4)  # basis points, keeps magnitudes sane

    # ---- event spacing ----
    ts = snaps["ts"].astype(np.uint64)
    dt = np.zeros(n, dtype=np.float64)
    dt[1:] = np.diff(ts.astype(np.int64)) / 1e6  # ms
    log_dt = np.log1p(np.maximum(dt, 0.0))

    eng = np.column_stack(
        [spread_ticks, micro_off, imb_l1, imb_l10]
        + ofi_cols
        + mlofi_cols
        + ret_cols
        + [log_dt]
    ).astype(np.float32)
    assert eng.shape[1] == len(ENG_FEATURE_NAMES)

    return FeatureSet(ts=ts, mid=mid, grid=grid, eng=eng, eng_names=list(ENG_FEATURE_NAMES))
