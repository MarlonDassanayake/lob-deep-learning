"""Walk-forward (time-ordered, expanding-window) splitting with embargo.

The day is split into K test segments covering its tail; fold ``f`` trains
on everything from the start of usable data up to an embargo gap before its
test segment, then tests on strictly later rows:

    fold 0:  train [0 ................ a0)   EMBARGO   test [t0, t1)
    fold 1:  train [0 ....................a1) EMBARGO   test [t1, t2)
    ...

* Train always precedes test in time — no lookahead.
* ``embargo_events`` rows between train end and test start exceed both the
  label's future horizon and the model's input window, so no training label
  peeks into the test window and no test input window reaches back into
  rows whose labels were trained on.
* The validation slice (for early stopping / threshold calibration it is
  part of *train-time* data) is the trailing fraction of the train range,
  also separated from test by the embargo.

All boundaries are expressed as row indices into the feature arrays and are
recorded in the evaluation report.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    fold: int
    train: tuple[int, int]  # [start, end)
    val: tuple[int, int]    # [start, end)  (follows train in time)
    test: tuple[int, int]   # [start, end)


def walk_forward_folds(
    n_rows: int,
    n_folds: int,
    first_test_frac: float,
    val_frac: float,
    embargo_events: int,
) -> list[Fold]:
    if not 0.0 < first_test_frac < 1.0:
        raise ValueError("first_test_frac must be in (0,1)")
    folds: list[Fold] = []
    test_width = (1.0 - first_test_frac) / n_folds
    for f in range(n_folds):
        t0 = int(n_rows * (first_test_frac + f * test_width))
        t1 = int(n_rows * (first_test_frac + (f + 1) * test_width)) if f < n_folds - 1 else n_rows
        fit_end = t0 - embargo_events
        if fit_end <= 0:
            raise ValueError("embargo leaves no training data")
        val_start = int(fit_end * (1.0 - val_frac))
        # embargo also between train and val so early stopping is not
        # informed by labels that overlap validation inputs
        train_end = max(0, val_start - embargo_events)
        folds.append(Fold(fold=f, train=(0, train_end), val=(val_start, fit_end), test=(t0, t1)))
    return folds


def check_no_leakage(folds: list[Fold], horizon_events: int, seq_len: int, embargo_events: int) -> None:
    """Raise if any fold's geometry could leak information."""
    if embargo_events < horizon_events + seq_len:
        raise ValueError(
            f"embargo_events ({embargo_events}) must be >= horizon + seq_len "
            f"({horizon_events} + {seq_len}) to prevent label/window overlap"
        )
    for fd in folds:
        assert fd.train[1] + embargo_events <= fd.val[0], (
            f"fold {fd.fold}: train must end at least {embargo_events} rows before val"
        )
        assert fd.val[1] + embargo_events <= fd.test[0], (
            f"fold {fd.fold}: val must end at least {embargo_events} rows before test"
        )
        assert fd.train[0] < fd.train[1] < fd.test[0], fd
