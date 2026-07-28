"""Export a trained CNN-LSTM fold for the C++ engine integration.

Usage:
    python scripts/export_model.py --weights artifacts/cnn_lstm_fold3.pt \
        --scaler artifacts/fold3_scaler.json --out integration/model

Writes:
  * ``model.ts``        TorchScript (consumed by the LibTorch C++ hook)
  * ``model.onnx``      ONNX (portable alternative, parity-checked here)
  * ``model_meta.json`` scaler stats / alpha / seq_len / feature names
  * ``model_meta.txt``  the same stats in a flat text format the C++ side
                        parses without a JSON dependency

so the C++ inference path normalises inputs with EXACTLY the
training-window statistics used in Python.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lobdl.features import ENG_FEATURE_NAMES
from lobdl.models.cnn_lstm import CNNLSTM


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--scaler", required=True)
    p.add_argument("--out", default="integration/model")
    p.add_argument("--seq-len", type=int, default=None)
    args = p.parse_args()

    meta = json.loads(Path(args.scaler).read_text())
    seq_len = args.seq_len or meta["seq_len"]

    model = CNNLSTM(n_eng=len(ENG_FEATURE_NAMES))
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    g = torch.zeros(1, 1, seq_len, 40)
    x = torch.zeros(1, seq_len, len(ENG_FEATURE_NAMES))

    # ---- TorchScript (primary artifact for the LibTorch C++ hook) ----
    traced = torch.jit.trace(model, (g, x))
    traced.save(f"{out}.ts")

    # ---- flat text metadata for the C++ side ----
    def _line(name: str, vals) -> str:
        return name + " " + " ".join(f"{v:.9g}" for v in vals) + "\n"

    with open(f"{out}_meta.txt", "w") as f:
        f.write(f"seq_len {seq_len}\n")
        f.write(f"n_eng {len(ENG_FEATURE_NAMES)}\n")
        f.write(f"alpha {meta['alpha']:.9g}\n")
        f.write(_line("grid_mean", meta["scaler"]["grid_mean"]))
        f.write(_line("grid_std", meta["scaler"]["grid_std"]))
        f.write(_line("eng_mean", meta["scaler"]["eng_mean"]))
        f.write(_line("eng_std", meta["scaler"]["eng_std"]))

    torch.onnx.export(
        model,
        (g, x),
        f"{out}.onnx",
        input_names=["grid", "eng"],
        output_names=["logits"],
        dynamic_axes={"grid": {0: "batch"}, "eng": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    meta["eng_names"] = ENG_FEATURE_NAMES
    Path(f"{out}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}.ts, {out}.onnx, {out}_meta.json, {out}_meta.txt (seq_len={seq_len})")

    # TorchScript parity
    with torch.no_grad():
        gg = torch.randn(2, 1, seq_len, 40)
        xx = torch.randn(2, seq_len, len(ENG_FEATURE_NAMES))
        err_ts = float((model(gg, xx) - traced(gg, xx)).abs().max())
    print(f"torchscript parity: max |logit diff| = {err_ts:.3e}")
    assert err_ts < 1e-4

    # parity check: ONNX Runtime vs PyTorch on random inputs
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(f"{out}.onnx", providers=["CPUExecutionProvider"])
        gg = torch.randn(3, 1, seq_len, 40)
        xx = torch.randn(3, seq_len, len(ENG_FEATURE_NAMES))
        with torch.no_grad():
            ref = model(gg, xx).numpy()
        got = sess.run(["logits"], {"grid": gg.numpy(), "eng": xx.numpy()})[0]
        err = float(np.abs(ref - got).max())
        print(f"onnxruntime parity: max |logit diff| = {err:.3e}")
        assert err < 1e-3, "ONNX export does not match PyTorch"
    except ImportError:
        print("onnxruntime not installed; skipped parity check")


if __name__ == "__main__":
    main()
