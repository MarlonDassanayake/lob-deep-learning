"""Metrics and the evaluation report.

Reports directional accuracy for the CNN-LSTM and the logistic-regression
baseline on the pooled walk-forward test set, and alongside it everything
needed to sanity-check that number: balanced accuracy, macro-F1, per-class
confusion matrices, the majority-class baseline, class balance, and the
exact split boundaries.  Short-horizon direction labels are frequently
imbalanced, so a raw accuracy figure on its own is not meaningful.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from lobdl.labels import CLASS_NAMES


@dataclass
class ModelEval:
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    confusion: list[list[int]]  # rows = true, cols = pred, order = CLASS_NAMES


@dataclass
class FoldReport:
    fold: int
    train_rows: tuple[int, int]
    val_rows: tuple[int, int]
    test_rows: tuple[int, int]
    train_utc: tuple[str, str]
    test_utc: tuple[str, str]
    alpha: float
    n_train_samples: int
    n_test_samples: int
    test_class_counts: dict[str, int] = field(default_factory=dict)
    majority_class_accuracy: float = 0.0
    cnn_lstm: ModelEval | None = None
    baseline: ModelEval | None = None
    train_seconds: float = 0.0
    best_epoch: int = -1


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> ModelEval:
    return ModelEval(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro")),
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    )


def majority_accuracy(y_true: np.ndarray) -> float:
    _, counts = np.unique(y_true, return_counts=True)
    return float(counts.max() / len(y_true))


def _fmt_confusion(cm: list[list[int]]) -> str:
    head = "              " + "".join(f"{'pred ' + c:>12}" for c in CLASS_NAMES)
    rows = [head]
    for i, c in enumerate(CLASS_NAMES):
        rows.append(f"    true {c:<5}" + "".join(f"{cm[i][j]:>12,}" for j in range(3)))
    return "\n".join(rows)


def render_report(meta: dict, folds: list[FoldReport], pooled: dict) -> str:
    L: list[str] = []
    A = L.append
    A("=" * 78)
    A("EVALUATION REPORT — Deep Learning for Limit Order Book Price Prediction")
    A("=" * 78)
    A("")
    A("Dataset")
    A(f"  source            : {meta['dataset']}")
    A(f"  symbol / session  : {meta['symbol']}  {meta['session_date']} (regular session, UTC)")
    A(f"  updates used      : {meta['rows_used']:,} 10-level snapshot rows "
      f"({meta['rows_used'] / 1e6:.2f}M) — one per MBO book event")
    A(f"                      applied by the C++ engine replay (after {meta['warmup_drop_s']:.0f}s warm-up drop)")
    A("")
    A("Labelling (event-time, smoothed mid-price direction)")
    A(f"  horizon h         : {meta['horizon_events']} events ahead (mean of mid over next h events)")
    A(f"  past window k     : {meta['past_window_events']} events (mean of mid over past k events)")
    A(f"  threshold alpha   : calibrated per fold on TRAIN ONLY (target flat fraction "
      f"{meta['target_flat']:.2f}); values per fold below")
    A(f"  median event gap  : {meta['median_dt_ms']:.2f} ms -> h = {meta['horizon_events']} events "
      f"~ {meta['horizon_ms_median']:.0f} ms of median event time")
    A("")
    A("Model input / split")
    A(f"  input window      : {meta['seq_len']} snapshots x 40-dim book grid + "
      f"{meta['n_eng']} engineered features per step")
    A(f"  walk-forward      : {meta['n_folds']} expanding-window folds, embargo "
      f"{meta['embargo_events']} events (>= horizon {meta['horizon_events']} + window {meta['seq_len']})")
    A(f"  anchor stride     : train {meta['train_stride']}, eval {meta['eval_stride']} "
      "(identical for model and baseline)")
    A("")
    A("Hardware / training")
    A(f"  device            : {meta['device_name']}")
    A(f"  torch             : {meta['torch_version']}  (CUDA available: {meta['cuda_available']})")
    A(f"  CNN-LSTM params   : {meta['n_params']:,}")
    A(f"  seed              : {meta['seed']}")
    A("")
    for fr in folds:
        A("-" * 78)
        A(f"FOLD {fr.fold}   train rows [{fr.train_rows[0]:,}, {fr.train_rows[1]:,})  "
          f"val [{fr.val_rows[0]:,}, {fr.val_rows[1]:,})  test [{fr.test_rows[0]:,}, {fr.test_rows[1]:,})")
        A(f"         train UTC {fr.train_utc[0]} .. {fr.train_utc[1]}")
        A(f"         test  UTC {fr.test_utc[0]} .. {fr.test_utc[1]}")
        A(f"         alpha = {fr.alpha:.3e}   train samples = {fr.n_train_samples:,}   "
          f"test samples = {fr.n_test_samples:,}")
        A(f"         test class counts: " + ", ".join(f"{k}={v:,}" for k, v in fr.test_class_counts.items()))
        A(f"         majority-class accuracy : {fr.majority_class_accuracy * 100:6.2f} %")
        if fr.baseline:
            A(f"         logistic regression     : acc {fr.baseline.accuracy * 100:6.2f} %   "
              f"bal-acc {fr.baseline.balanced_accuracy * 100:6.2f} %   macro-F1 {fr.baseline.macro_f1:.4f}")
        if fr.cnn_lstm:
            A(f"         CNN-LSTM                : acc {fr.cnn_lstm.accuracy * 100:6.2f} %   "
              f"bal-acc {fr.cnn_lstm.balanced_accuracy * 100:6.2f} %   macro-F1 {fr.cnn_lstm.macro_f1:.4f}"
              f"   (best epoch {fr.best_epoch}, {fr.train_seconds:.0f}s)")
    A("-" * 78)
    A("")
    A("POOLED WALK-FORWARD TEST SET (all folds concatenated, strictly out-of-sample)")
    A(f"  test samples               : {pooled['n_samples']:,}")
    A(f"  class counts               : " + ", ".join(f"{k}={v:,}" for k, v in pooled['class_counts'].items()))
    A(f"  majority-class accuracy    : {pooled['majority_accuracy'] * 100:6.2f} %")
    A(f"  logistic regression        : {pooled['baseline'].accuracy * 100:6.2f} %   "
      f"(bal-acc {pooled['baseline'].balanced_accuracy * 100:6.2f} %, macro-F1 {pooled['baseline'].macro_f1:.4f})")
    A(f"  CNN-LSTM                   : {pooled['cnn_lstm'].accuracy * 100:6.2f} %   "
      f"(bal-acc {pooled['cnn_lstm'].balanced_accuracy * 100:6.2f} %, macro-F1 {pooled['cnn_lstm'].macro_f1:.4f})")
    A("")
    A("  CNN-LSTM confusion matrix (pooled test):")
    A(_fmt_confusion(pooled["cnn_lstm"].confusion))
    A("")
    A("  Logistic-regression confusion matrix (pooled test):")
    A(_fmt_confusion(pooled["baseline"].confusion))
    A("=" * 78)
    return "\n".join(L)


def save_report(out_dir: str | Path, meta: dict, folds: list[FoldReport], pooled: dict) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = render_report(meta, folds, pooled)
    (out / "evaluation_report.txt").write_text(text)

    def _ser(o):
        if isinstance(o, ModelEval):
            return asdict(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(type(o))

    payload = {"meta": meta, "folds": [asdict(f) for f in folds], "pooled": pooled}
    (out / "evaluation_report.json").write_text(json.dumps(payload, indent=2, default=_ser))
    return text
