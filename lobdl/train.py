"""End-to-end pipeline: features -> walk-forward folds -> CNN-LSTM + baseline
-> evaluation report.

Run:  python -m lobdl.train --config configs/aapl_20240109.yaml

Stages can be run separately (``--stage prepare`` / ``train`` / ``all``);
``prepare`` caches the feature arrays to Parquet so the Colab GPU run does
not repeat the C++ replay or feature engineering.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from lobdl.config import Config
from lobdl.data.dataset import LOBWindowDataset, Scaler, anchor_indices
from lobdl.data.snapshots import load_snapshots
from lobdl.evaluate import (
    FoldReport,
    evaluate_predictions,
    majority_accuracy,
    save_report,
)
from lobdl.features import ENG_FEATURE_NAMES, compute_features
from lobdl.labels import CLASS_NAMES, apply_threshold, calibrate_threshold, smoothed_returns
from lobdl.models.baseline import predict_baseline, train_baseline
from lobdl.models.cnn_lstm import CNNLSTM
from lobdl.split import check_no_leakage, walk_forward_folds


# --------------------------------------------------------------------------
# stage: prepare
# --------------------------------------------------------------------------

def prepare(cfg: Config) -> Path:
    """Snapshot binary -> features Parquet (pyarrow)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(cfg.out_dir) / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    snaps = load_snapshots(cfg.snapshots_bin, warmup_drop_s=cfg.warmup_drop_s)
    fs = compute_features(snaps)
    cols: dict[str, pa.Array] = {
        "ts": pa.array(fs.ts),
        "mid": pa.array(fs.mid),
    }
    for j in range(40):
        cols[f"grid_{j}"] = pa.array(fs.grid[:, j])
    for j, name in enumerate(fs.eng_names):
        cols[f"eng_{name}"] = pa.array(fs.eng[:, j])
    pq.write_table(pa.table(cols), out, compression="zstd")
    print(f"[prepare] {len(fs.ts):,} rows -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return out


def load_features(cfg: Config):
    """Load cached Parquet features (pyarrow) into numpy arrays."""
    import pyarrow.parquet as pq

    path = Path(cfg.out_dir) / "features.parquet"
    if not path.exists():
        prepare(cfg)
    else:
        print(f"[load] reusing cached {path} — delete it if snapshots_bin/warmup changed")
    t = pq.read_table(path)
    ts = t["ts"].to_numpy()
    mid = t["mid"].to_numpy()
    grid = np.column_stack([t[f"grid_{j}"].to_numpy() for j in range(40)]).astype(np.float32)
    eng = np.column_stack(
        [t[f"eng_{n}"].to_numpy() for n in ENG_FEATURE_NAMES]
    ).astype(np.float32)
    return ts, mid, grid, eng


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for g, x, _ in loader:
            g, x = g.to(device, non_blocking=True), x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logits = model(g, x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def run(cfg: Config) -> None:
    device = cfg.resolved_device()
    _seed_everything(cfg.seed)

    ts, mid, grid, eng = load_features(cfg)
    n = len(ts)
    r, valid = smoothed_returns(mid, cfg.past_window_events, cfg.horizon_events)

    folds = walk_forward_folds(
        n, cfg.n_folds, cfg.first_test_frac, cfg.val_frac, cfg.embargo_events
    )
    check_no_leakage(folds, cfg.horizon_events, cfg.seq_len, cfg.embargo_events)

    dt_ms = np.diff(ts.astype(np.int64)) / 1e6
    median_dt = float(np.median(dt_ms))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_reports: list[FoldReport] = []
    pooled_true: list[np.ndarray] = []
    pooled_pred_nn: list[np.ndarray] = []
    pooled_pred_lr: list[np.ndarray] = []
    n_params = None

    def _utc(i: int) -> str:
        return datetime.fromtimestamp(ts[min(i, n - 1)] / 1e9, tz=timezone.utc).strftime("%H:%M:%S")

    for fd in folds:
        t_start = time.time()
        # ---- labels: threshold calibrated on this fold's TRAIN rows only ----
        tr0, tr1 = fd.train
        va0, va1 = fd.val
        te0, te1 = fd.test
        alpha = calibrate_threshold(r[tr0:tr1][valid[tr0:tr1]], cfg.label_threshold_target_flat) \
            if cfg.label_threshold is None else cfg.label_threshold
        labels = apply_threshold(r, alpha)

        # ---- anchors (valid label + full past window) ----
        def _anchors(lo, hi, stride):
            a = anchor_indices(lo, hi, max(cfg.seq_len, cfg.past_window_events),
                               stride, n, cfg.horizon_events)
            return a[valid[a]]

        a_tr = _anchors(tr0, tr1, cfg.train_stride)
        a_va = _anchors(va0, va1, cfg.eval_stride)
        a_te = _anchors(te0, te1, cfg.eval_stride)

        # ---- scaling: train rows only ----
        scaler = Scaler.fit(grid, eng, fd.train)

        ds_tr = LOBWindowDataset(grid, eng, labels, a_tr, cfg.seq_len, scaler)
        ds_va = LOBWindowDataset(grid, eng, labels, a_va, cfg.seq_len, scaler)
        ds_te = LOBWindowDataset(grid, eng, labels, a_te, cfg.seq_len, scaler)
        pin = device == "cuda"
        dl_tr = DataLoader(ds_tr, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                           pin_memory=pin, drop_last=True)
        dl_va = DataLoader(ds_va, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
        dl_te = DataLoader(ds_te, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

        # ---- CNN-LSTM ----
        model = CNNLSTM(n_eng=eng.shape[1]).to(device)
        n_params = model.num_parameters()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
        loss_fn = nn.CrossEntropyLoss()
        amp = torch.amp.GradScaler("cuda", enabled=device == "cuda")

        from sklearn.metrics import f1_score

        best_f1, best_state, best_epoch, since_best = -1.0, None, -1, 0
        for epoch in range(cfg.epochs):
            model.train()
            for g, x, y in dl_tr:
                g = g.to(device, non_blocking=True)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                    loss = loss_fn(model(g, x), y)
                amp.scale(loss).backward()
                amp.step(opt)
                amp.update()
            va_pred = _predict(model, dl_va, device)
            va_f1 = f1_score(labels[a_va], va_pred, average="macro")
            sched.step(va_f1)
            print(f"[fold {fd.fold}] epoch {epoch}: val macro-F1 {va_f1:.4f}")
            if va_f1 > best_f1:
                best_f1, best_epoch, since_best = va_f1, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                since_best += 1
                if since_best >= cfg.patience:
                    print(f"[fold {fd.fold}] early stop at epoch {epoch}")
                    break
        model.load_state_dict(best_state)
        te_pred_nn = _predict(model, dl_te, device)

        # ---- baseline: same features, same anchors, same split ----
        lr_scaler, lr_clf = train_baseline(eng, labels, a_tr, cfg.baseline_max_iter, cfg.seed)
        te_pred_lr = predict_baseline(lr_scaler, lr_clf, eng, a_te)

        y_te = labels[a_te]
        uniq, counts = np.unique(y_te, return_counts=True)
        fr = FoldReport(
            fold=fd.fold,
            train_rows=fd.train, val_rows=fd.val, test_rows=fd.test,
            train_utc=(_utc(tr0), _utc(tr1)), test_utc=(_utc(te0), _utc(te1)),
            alpha=float(alpha),
            n_train_samples=len(a_tr), n_test_samples=len(a_te),
            test_class_counts={CLASS_NAMES[u]: int(c) for u, c in zip(uniq, counts)},
            majority_class_accuracy=majority_accuracy(y_te),
            cnn_lstm=evaluate_predictions(y_te, te_pred_nn),
            baseline=evaluate_predictions(y_te, te_pred_lr),
            train_seconds=time.time() - t_start,
            best_epoch=best_epoch,
        )
        fold_reports.append(fr)
        pooled_true.append(y_te)
        pooled_pred_nn.append(te_pred_nn)
        pooled_pred_lr.append(te_pred_lr)

        # ---- persist fold artifacts ----
        torch.save(model.state_dict(), out_dir / f"cnn_lstm_fold{fd.fold}.pt")
        (out_dir / f"fold{fd.fold}_scaler.json").write_text(
            json.dumps({"scaler": scaler.to_dict(), "alpha": float(alpha),
                        "seq_len": cfg.seq_len, "eng_names": ENG_FEATURE_NAMES}))
        print(f"[fold {fd.fold}] CNN-LSTM acc {fr.cnn_lstm.accuracy:.4f} | "
              f"LR acc {fr.baseline.accuracy:.4f} | majority {fr.majority_class_accuracy:.4f}")

    # ---- pooled ----
    y_all = np.concatenate(pooled_true)
    nn_all = np.concatenate(pooled_pred_nn)
    lr_all = np.concatenate(pooled_pred_lr)
    uniq, counts = np.unique(y_all, return_counts=True)
    pooled = {
        "n_samples": int(len(y_all)),
        "class_counts": {CLASS_NAMES[u]: int(c) for u, c in zip(uniq, counts)},
        "majority_accuracy": majority_accuracy(y_all),
        "cnn_lstm": evaluate_predictions(y_all, nn_all),
        "baseline": evaluate_predictions(y_all, lr_all),
    }

    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    meta = {
        "dataset": cfg.dataset_name,
        "symbol": cfg.symbol,
        "session_date": cfg.session_date,
        "mbo_records": int(n),  # rows are 1:1 with applied MBO events
        "rows_used": int(n),
        "warmup_drop_s": cfg.warmup_drop_s,
        "horizon_events": cfg.horizon_events,
        "past_window_events": cfg.past_window_events,
        "target_flat": cfg.label_threshold_target_flat,
        "median_dt_ms": median_dt,
        "horizon_ms_median": median_dt * cfg.horizon_events,
        "seq_len": cfg.seq_len,
        "n_eng": eng.shape[1],
        "n_folds": cfg.n_folds,
        "embargo_events": cfg.embargo_events,
        "train_stride": cfg.train_stride,
        "eval_stride": cfg.eval_stride,
        "device_name": device_name,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "n_params": int(n_params),
        "seed": cfg.seed,
    }
    text = save_report(cfg.out_dir, meta, fold_reports, pooled)
    print()
    print(text)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=["prepare", "all"], default="all")
    args = p.parse_args()
    cfg = Config.load(args.config)
    cfg.dump(Path(cfg.out_dir) / "config_used.yaml")
    if args.stage == "prepare":
        prepare(cfg)
        return
    run(cfg)


if __name__ == "__main__":
    main()
