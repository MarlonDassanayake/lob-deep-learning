"""CNN-LSTM for 10-level LOB windows (DeepLOB-style).

Architecture (Zhang, Zohren & Roberts 2019, adapted):

* Convolutional feature extractor over the (time x book) grid.  The book
  axis is folded hierarchically, mirroring its structure:
    - (1,2) stride-(1,2) conv pairs price-with-size at each level,
    - a second (1,2) stride-(1,2) conv pairs bid-with-ask,
    - a (1,10) conv collapses the 10 levels into one micro-feature column.
  Time-axis (4,1) convs use 'same' padding so the sequence length is
  preserved for the recurrent head (every row of the window is strictly
  past data relative to the prediction time, so within-window padding
  cannot leak future information).
* An inception block (1x1, 3x1, 5x1, pooled branches) widens the per-step
  representation.
* The engineered microstructure features (OFI, microprice, ...) are
  concatenated per time step, and an LSTM reads the sequence; the last
  hidden state feeds a linear classifier over {down, flat, up}.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_ch: int, out_ch: int, fold: tuple[int, int], stride: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=fold, stride=stride),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_ch),
        nn.Conv2d(out_ch, out_ch, kernel_size=(4, 1), padding="same"),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_ch),
        nn.Conv2d(out_ch, out_ch, kernel_size=(4, 1), padding="same"),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_ch),
    )


class _Inception(nn.Module):
    def __init__(self, in_ch: int, branch_ch: int) -> None:
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(branch_ch),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(branch_ch),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(branch_ch),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(branch_ch),
        )
        self.b3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_ch, branch_ch, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(branch_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)


class CNNLSTM(nn.Module):
    def __init__(
        self,
        n_eng: int,
        conv_ch: int = 32,
        inception_ch: int = 64,
        lstm_hidden: int = 64,
        n_classes: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block1 = _conv_block(1, conv_ch, fold=(1, 2), stride=(1, 2))       # 40 -> 20
        self.block2 = _conv_block(conv_ch, conv_ch, fold=(1, 2), stride=(1, 2))  # 20 -> 10
        self.block3 = _conv_block(conv_ch, conv_ch, fold=(1, 10), stride=(1, 1))  # 10 -> 1
        self.inception = _Inception(conv_ch, inception_ch)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=3 * inception_ch + n_eng,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(lstm_hidden, n_classes)

    def forward(self, grid: torch.Tensor, eng: torch.Tensor) -> torch.Tensor:
        """grid: (B, 1, T, 40); eng: (B, T, E) -> logits (B, 3)."""
        z = self.block1(grid)
        z = self.block2(z)
        z = self.block3(z)          # (B, C, T, 1)
        z = self.inception(z)       # (B, 3*C', T, 1)
        z = z.squeeze(-1).permute(0, 2, 1)  # (B, T, 3*C')
        z = torch.cat([z, eng], dim=-1)
        z = self.dropout(z)
        out, _ = self.lstm(z)
        return self.head(out[:, -1, :])

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
