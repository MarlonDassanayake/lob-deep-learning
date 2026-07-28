#!/usr/bin/env bash
# Reproduce everything from one command.
#
#   ./scripts/run_all.sh /path/to/limit-order-book /path/to/aapl_20240109.mbo.dbn
#
# 1. builds the C++ tools against the order-book engine
# 2. replays the ITCH feed -> 10-level snapshots
# 3. runs tests
# 4. trains + evaluates (CUDA if available, else use configs/quick_cpu.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."

ENGINE_DIR=${1:?usage: run_all.sh <limit-order-book dir> <mbo.dbn>}
MBO=${2:?usage: run_all.sh <limit-order-book dir> <mbo.dbn>}

cmake -S cpp -B cpp/build -DLOB_ENGINE_DIR="$ENGINE_DIR" >/dev/null
cmake --build cpp/build -j >/dev/null

mkdir -p data
cpp/build/dump_snapshots "$MBO" data/aapl_20240109.snapshots.bin

python -m pytest tests/ -q

CONFIG=configs/aapl_20240109.yaml
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "NOTE: no CUDA GPU detected - running the CPU smoke config instead."
  echo "      The reportable numbers come from the full config on a CUDA GPU"
  echo "      (see notebooks/train_colab.ipynb)."
  CONFIG=configs/quick_cpu.yaml
fi
python -m lobdl.train --config "$CONFIG"
