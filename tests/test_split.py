import pytest

from lobdl.split import check_no_leakage, walk_forward_folds


def test_walk_forward_geometry():
    n = 1_000_000
    folds = walk_forward_folds(n, n_folds=4, first_test_frac=0.6, val_frac=0.1, embargo_events=200)
    assert len(folds) == 4
    check_no_leakage(folds, horizon_events=100, seq_len=100, embargo_events=200)

    prev_test_end = 0
    for fd in folds:
        # strict time ordering with embargo gaps
        assert fd.train[0] == 0
        assert fd.train[1] + 200 <= fd.val[0]
        assert fd.val[1] + 200 <= fd.test[0]
        # test segments tile the tail without overlap
        assert fd.test[0] >= prev_test_end
        prev_test_end = fd.test[1]
    assert folds[-1].test[1] == n
    assert folds[0].test[0] == int(n * 0.6)


def test_embargo_must_cover_horizon_plus_window():
    folds = walk_forward_folds(1000, 2, 0.6, 0.1, embargo_events=50)
    with pytest.raises(ValueError):
        check_no_leakage(folds, horizon_events=100, seq_len=100, embargo_events=50)


def test_expanding_window():
    folds = walk_forward_folds(1_000_000, 4, 0.6, 0.1, 200)
    ends = [fd.train[1] for fd in folds]
    assert ends == sorted(ends) and ends[0] < ends[-1]
