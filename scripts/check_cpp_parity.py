"""Verify the C++ engine integration reproduces the Python pipeline.

Runs the SAME rows through both paths:
  * C++ : engine replay -> feature_builder.hpp -> TorchScript (CSV from
          run_live_inference --csv)
  * Py  : cached features.parquet -> Scaler -> CNNLSTM weights

and compares logits row by row.  Passing this means the C++ hook's book
reconstruction, feature engineering, normalisation and model execution all
match the training pipeline.

Usage:
    python scripts/check_cpp_parity.py --csv /tmp/cpp_preds.csv \
        --config configs/quick_cpu.yaml --weights artifacts_quick/cnn_lstm_fold1.pt \
        --scaler artifacts_quick/fold1_scaler.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from lobdl.config import Config
from lobdl.data.dataset import Scaler
from lobdl.features import ENG_FEATURE_NAMES
from lobdl.models.cnn_lstm import CNNLSTM
from lobdl.train import load_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--scaler", required=True)
    p.add_argument("--tol", type=float, default=2e-3)
    args = p.parse_args()

    cfg = Config.load(args.config)
    meta = json.loads(open(args.scaler).read())
    scaler = Scaler.from_dict(meta["scaler"])
    seq_len = meta["seq_len"]

    ts, mid, grid, eng = load_features(cfg)
    cpp = pd.read_csv(args.csv)

    model = CNNLSTM(n_eng=len(ENG_FEATURE_NAMES))
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    # timestamp alignment first: C++ rows must be the same events
    rows = cpp["row"].to_numpy()
    ts_match = (ts[rows].astype(np.uint64) == cpp["ts"].to_numpy(np.uint64)).mean()

    gs, xs = [], []
    for t in rows:
        s = t - seq_len + 1
        gs.append((grid[s : t + 1] - scaler.grid_mean) / scaler.grid_std)
        xs.append((eng[s : t + 1] - scaler.eng_mean) / scaler.eng_std)
    g = torch.from_numpy(np.stack(gs)).unsqueeze(1)
    x = torch.from_numpy(np.stack(xs))
    with torch.no_grad():
        py_logits = model(g, x).numpy()

    cpp_logits = cpp[["logit_down", "logit_flat", "logit_up"]].to_numpy(np.float32)
    diff = np.abs(py_logits - cpp_logits)
    pred_agree = (py_logits.argmax(1) == cpp["pred"].to_numpy()).mean()

    print(f"rows compared          : {len(rows)}")
    print(f"timestamp alignment    : {ts_match * 100:.2f} %")
    print(f"max |logit diff|       : {diff.max():.3e}")
    print(f"mean |logit diff|      : {diff.mean():.3e}")
    print(f"prediction agreement   : {pred_agree * 100:.2f} %")
    assert ts_match == 1.0, "C++ and Python rows are not the same events"
    assert diff.max() < args.tol, f"logit mismatch exceeds tol={args.tol}"
    assert pred_agree == 1.0, "prediction disagreement between C++ and Python"
    print("PARITY OK — C++ engine integration matches the Python pipeline.")


if __name__ == "__main__":
    main()
