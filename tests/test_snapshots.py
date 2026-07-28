"""Binary layout must stay in sync with cpp/dump_snapshots.cpp."""

import numpy as np

from lobdl.data.snapshots import SNAPSHOT_DTYPE, load_snapshots


def test_row_is_256_bytes():
    assert SNAPSHOT_DTYPE.itemsize == 256


def test_roundtrip(tmp_path):
    rows = np.zeros(10, dtype=SNAPSHOT_DTYPE)
    rows["ts"] = np.arange(10) * 1_000_000_000 + 1_700_000_000_000_000_000
    rows["seq"] = np.arange(10)
    rows["bid_px"][:, 0] = int(185e9)
    rows["ask_px"][:, 0] = int(185.01e9)
    p = tmp_path / "snap.bin"
    rows.tofile(p)
    back = load_snapshots(p)
    np.testing.assert_array_equal(back["ts"], rows["ts"])
    np.testing.assert_array_equal(back["bid_px"], rows["bid_px"])


def test_warmup_drop(tmp_path):
    rows = np.zeros(10, dtype=SNAPSHOT_DTYPE)
    rows["ts"] = np.arange(10) * 1_000_000_000 + 1_700_000_000_000_000_000  # 1s apart
    p = tmp_path / "snap.bin"
    rows.tofile(p)
    back = load_snapshots(p, warmup_drop_s=3.5)
    assert len(back) == 6  # rows at t0+4s .. t0+9s remain
