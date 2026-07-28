"""lobdl — deep learning for limit-order-book price prediction.

End-to-end PyTorch pipeline: 10-level LOB snapshots (produced by the
C++ limit-order-book engine replaying real Nasdaq TotalView-ITCH data) ->
causal microstructure features -> smoothed mid-price direction labels ->
CNN-LSTM (DeepLOB-style) vs logistic-regression baseline, evaluated
walk-forward with no lookahead.
"""

__version__ = "1.0.0"
