# Deep Learning for Limit Order Book Price Prediction (CNN–LSTM)

A CNN–LSTM (DeepLOB-style) predicts short-term **mid-price direction** (down / flat / up)
from **10-level limit-order-book snapshots** reconstructed from real **Nasdaq
TotalView-ITCH** market data, against a fair **logistic-regression baseline** on the same
engineered microstructure features — evaluated **walk-forward with no lookahead**.

The LOB snapshots are produced by, and the trained model runs inside, my
[C++ limit-order-book engine](https://github.com/marlondassanayake/limit-order-book):
the engine replays the ITCH order-level feed (`mbo`), rebuilds the book, emits
10-level snapshots for training, and later executes the exported TorchScript model on
its live book state via LibTorch — verified to produce **identical predictions** to the
Python pipeline (`scripts/check_cpp_parity.py`).

```
                     Databento DBN (XNAS.ITCH, mbo — order-level feed)
                                        │
                       ┌────────────────▼─────────────────┐
                       │     C++ engine (ITCH replay)      │
                       │   order book rebuild, O(1) ops    │
                       └───────┬───────────────────┬──────┘
              cpp/dump_snapshots               cpp/lob_inference
                       │                               │
        10-level snapshots (3.5M rows)      live book state ──► features
                       │                               │        (C++ mirror)
     ┌─────────────────▼──────────────────┐            │
     │        Python pipeline (lobdl)      │            ▼
     │  microstructure features + labels   │   TorchScript CNN–LSTM
     │  walk-forward folds (no lookahead)  │   (LibTorch, CPU/GPU)
     │  CNN–LSTM (CUDA)  vs  logistic reg  │            │
     └─────────────────┬──────────────────┘     predictions + latency
                       │
              evaluation_report.txt
```

## Model

```
input:  (batch, 1, 100, 40)  — 100 snapshots × [10 ask px | 10 ask sz | 10 bid px | 10 bid sz]
        (batch, 100, 14)     — 14 engineered features per snapshot

conv block 1   (1,2) stride (1,2)  + 2×(4,1) 'same'   40 → 20   pairs price↔size
conv block 2   (1,2) stride (1,2)  + 2×(4,1) 'same'   20 → 10   pairs bid↔ask
conv block 3   (1,10)              + 2×(4,1) 'same'   10 → 1    collapses levels
inception      1×1 / 3×1 / 5×1 / pool branches        32 → 192 channels
concat         192 CNN channels + 14 engineered features per time step
LSTM           hidden 64, last state
linear         → 3 logits (down / flat / up)          ≈ 147k parameters
```

Engineered features (all **causal** — functions of rows ≤ t only, tested):
order-flow imbalance (L1, Cont–Kukanov–Stoikov event rule) and multi-level OFI,
each as rolling sums over 10/50/100 events (signed-log compressed); microprice
offset from mid; bid/ask spread; L1 and 10-level depth imbalance; short log-mid
returns over 10/50/100 events; event arrival spacing. Book prices enter the grid
as tick offsets from the current mid (stationary); sizes as log1p.

## Labelling

Smoothed mid-price direction at an event-time horizon: with `m₋(t)` = mean mid over
the past 100 events and `m₊(t)` = mean mid over the next 100 events,
`r(t) = (m₊ − m₋)/m₋` is thresholded at ±α → {down, flat, up}. Smoothing both windows
suppresses bid-ask bounce. α is calibrated **on each fold's training window only**
(quantile targeting ≈ 34% flat) and applied unchanged to its test window.

## Walk-forward evaluation — why there is no leakage

* **Time-ordered expanding-window folds:** fold *k* trains on the start of the session
  and tests on a strictly later segment; the four test segments tile the last 40% of
  the day. No shuffling anywhere.
* **Embargo:** 200 events (≥ label horizon 100 + input window 100) separate train/val
  and val/test boundaries, so no training label's future window overlaps test inputs
  and no test input window reaches back into trained-on rows.
* **Train-only statistics:** feature normalisation and the label threshold α are fit
  on the training window only; the baseline's scaler likewise.
* **Causal features:** every feature at time *t* uses rows ≤ *t*; enforced by tests
  that perturb the future and assert features at *t* are unchanged
  (`tests/test_features.py`, `tests/test_dataset.py`, `tests/test_split.py`).
* **Fair baseline:** the logistic regression sees the same engineered features, the
  same anchors, the same split, the same standardisation discipline.

## Results (walk-forward test set, out-of-sample)

<!-- numbers come from artifacts/evaluation_report.txt (full CUDA run,
     notebooks/train_colab.ipynb) — regenerate, never edit by hand -->

Pooled over all 4 walk-forward folds (279,008 strictly out-of-sample test samples):

| | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| majority class | 35.57 % | – | – |
| logistic regression | 64.54 % | 64.90 % | 0.6500 |
| **CNN–LSTM** | **66.57 %** | **66.67 %** | **0.6719** |

The CNN–LSTM beats the logistic baseline in every fold, and the gap widens as the
training window grows (fold 3: 68.9 % vs 65.4 %). Dataset: 3.49 million order-book
updates (AAPL, 2024-01-09, full regular session, XNAS.ITCH via Databento); trained
on an NVIDIA Tesla T4 (CUDA). Confusion matrices, per-fold numbers, split
boundaries, and α values are in `artifacts/evaluation_report.txt`.

Short-horizon direction prediction is hard; the meaningful comparison is the
CNN–LSTM against the majority-class and logistic-regression baselines on balanced
metrics, not the raw accuracy in isolation.

## Reproduce

```bash
# 0) deps (Python ≥3.10):
pip install -e .

# 1) produce 10-level snapshots with the C++ engine (once):
cmake -S cpp -B cpp/build -DLOB_ENGINE_DIR=/path/to/limit-order-book
cmake --build cpp/build -j
cpp/build/dump_snapshots /path/to/aapl_20240109.mbo.dbn data/aapl_20240109.snapshots.bin

# 2) everything else (features → training → evaluation → report):
python -m lobdl.train --config configs/aapl_20240109.yaml     # full run (CUDA)
python -m lobdl.train --config configs/quick_cpu.yaml         # CPU smoke test

# 3) tests (feature causality, label rule, split geometry, binary layout):
python -m pytest tests/ -q
```

The full run needs an NVIDIA GPU — `notebooks/train_colab.ipynb` runs it end-to-end
on a free Colab T4 and saves the report + weights.

## C++ engine integration

```bash
# export the trained model (TorchScript + ONNX + training-window scaler stats)
python scripts/export_model.py --weights artifacts/cnn_lstm_fold3.pt \
    --scaler artifacts/fold3_scaler.json --out integration/model

# run it inside the engine over a live replay of the ITCH feed
cpp/build/run_live_inference /path/to/aapl_20240109.mbo.dbn \
    integration/model.ts integration/model_meta.txt --stride 1000 --csv preds.csv

# prove the C++ path matches the Python pipeline (features, scaling, model)
python scripts/check_cpp_parity.py --csv preds.csv --config configs/aapl_20240109.yaml \
    --weights artifacts/cnn_lstm_fold3.pt --scaler artifacts/fold3_scaler.json
```

`run_live_inference` replays the order-level feed through the engine, rebuilds the
book, computes the same features in C++ (`cpp/lob_inference/feature_builder.hpp`),
normalises with the training-window statistics, and runs the TorchScript model via
LibTorch — printing prediction counts and per-inference latency percentiles.

## Data

Real market data is **not committed** (see `.gitignore`). Source: Databento
`XNAS.ITCH`, schema `mbo`, AAPL 2024-01-09 regular session — the same file my
order-book engine's benchmarks use. Book reconstruction was cross-validated against
Databento's `mbp-1` top-of-book feed: 99.5% exact best-bid/ask agreement, mean
|mid diff| &lt; $0.0001 (residual differences stem from orders resting since before
the intraday window start, which no MBO replay can recover).

## Layout

```
lobdl/            Python package
  data/           binary snapshot reader, windowed torch Dataset, train-only Scaler
  features/       causal microstructure features (OFI, microprice, imbalances, …)
  labels.py       smoothed mid-price direction labels
  split.py        walk-forward folds + embargo + leakage checks
  models/         CNN–LSTM (DeepLOB-style) and the logistic-regression baseline
  train.py        end-to-end pipeline (prepare → train → evaluate → report)
  evaluate.py     metrics + the evaluation report
cpp/              dump_snapshots (engine → training data), lob_inference (engine → model)
configs/          full-run and CPU smoke-test configs
notebooks/        Colab CUDA training notebook
scripts/          model export (TorchScript/ONNX), C++ parity check
tests/            causality / labelling / split-geometry / layout tests (pytest)
```
