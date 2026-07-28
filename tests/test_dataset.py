import numpy as np
import torch

from lobdl.data.dataset import LOBWindowDataset, Scaler, anchor_indices


def _arrays(n=500, e=14, seed=0):
    rng = np.random.default_rng(seed)
    grid = rng.normal(size=(n, 40)).astype(np.float32)
    eng = rng.normal(size=(n, e)).astype(np.float32)
    labels = rng.integers(0, 3, size=n).astype(np.int8)
    return grid, eng, labels


def test_anchor_bounds_respect_window_and_horizon():
    a = anchor_indices(lo=0, hi=500, seq_len=100, stride=1, n_rows=500, horizon=50)
    assert a.min() == 99          # full past window must fit
    assert a.max() == 449         # full future label window must fit


def test_window_content_and_shape():
    grid, eng, labels = _arrays()
    scaler = Scaler.fit(grid, eng, (0, 300))
    a = np.array([120])
    ds = LOBWindowDataset(grid, eng, labels, a, seq_len=100, scaler=scaler)
    g, x, y = ds[0]
    assert g.shape == (1, 100, 40) and x.shape == (100, 14)
    # window ends exactly at the anchor row
    expected_last = (grid[120] - scaler.grid_mean) / scaler.grid_std
    torch.testing.assert_close(g[0, -1], torch.from_numpy(expected_last))
    assert y == int(labels[120])


def test_sample_uses_only_past_rows():
    grid, eng, labels = _arrays(seed=1)
    scaler = Scaler.fit(grid, eng, (0, 300))
    a = np.array([200])
    ds = LOBWindowDataset(grid, eng, labels, a, seq_len=100, scaler=scaler)
    g1, x1, _ = ds[0]
    grid[201:] = 999.0  # mutate the future
    eng[201:] = -999.0
    g2, x2, _ = ds[0]
    torch.testing.assert_close(g1, g2)
    torch.testing.assert_close(x1, x2)


def test_scaler_fit_on_train_rows_only():
    grid, eng, labels = _arrays(seed=2)
    s1 = Scaler.fit(grid, eng, (0, 300))
    grid2 = grid.copy()
    grid2[300:] = 1e6  # test rows must not influence the scaler
    s2 = Scaler.fit(grid2, eng, (0, 300))
    np.testing.assert_array_equal(s1.grid_mean, s2.grid_mean)
    np.testing.assert_array_equal(s1.grid_std, s2.grid_std)
