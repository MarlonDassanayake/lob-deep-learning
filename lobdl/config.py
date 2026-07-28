"""Run configuration.

One dataclass, loadable from YAML, so every number that shapes the
experiment (horizon, threshold, window, split boundaries, seeds) is
recorded in one place and lands verbatim in the evaluation report.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    # ---- data ----
    snapshots_bin: str = "data/aapl_20240109.snapshots.bin"
    dataset_name: str = "XNAS.ITCH (Nasdaq TotalView-ITCH via Databento)"
    symbol: str = "AAPL"
    session_date: str = "2024-01-09"
    warmup_drop_s: float = 60.0     # drop the first N seconds after file start
    price_scale: float = 1e-9       # DBN fixed-point scale

    # ---- labelling (event-time) ----
    horizon_events: int = 100       # h: future window for the smoothed mid
    past_window_events: int = 100   # k: past window for the smoothed mid
    label_threshold: float | None = None  # alpha; None -> calibrated on TRAIN only
    label_threshold_target_flat: float = 0.34  # calibrate alpha so ~this frac of TRAIN is flat

    # ---- model input ----
    seq_len: int = 100              # T: snapshots per input window
    train_stride: int = 5           # subsample training windows (memory/speed)
    eval_stride: int = 5            # subsample eval windows (kept = for fairness)

    # ---- walk-forward split (fractions of usable rows, time-ordered) ----
    n_folds: int = 4
    first_test_frac: float = 0.6    # fold 1 tests on [0.6, 0.7), etc.
    val_frac: float = 0.1           # tail of each train segment used for early stopping
    embargo_events: int = 200       # gap >= horizon + seq_len between train and test

    # ---- training ----
    batch_size: int = 256
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 3               # early stopping on val macro-F1
    num_workers: int = 2
    seed: int = 7
    device: str = "auto"            # auto -> cuda if available else cpu

    # ---- baseline ----
    baseline_max_iter: int = 200

    # ---- output ----
    out_dir: str = "artifacts"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def dump(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(dataclasses.asdict(self), f, sort_keys=False)
