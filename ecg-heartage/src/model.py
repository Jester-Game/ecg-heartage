"""1D CNN with two heads: age (regression) and sex (binary).

Deliberately small. The device has to run this, and a 21k-record dataset does not support a
large model. Roughly 200k parameters.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ECGNet(nn.Module):
    """Input (B, 1, 1000) -> age scalar + sex logit."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.stem = ConvBlock(1, w, k=15, stride=2)
        self.body = nn.Sequential(
            ConvBlock(w, w, k=7), nn.MaxPool1d(2),
            ConvBlock(w, w * 2, k=7), nn.MaxPool1d(2),
            ConvBlock(w * 2, w * 2, k=5), nn.MaxPool1d(2),
            ConvBlock(w * 2, w * 4, k=5), nn.MaxPool1d(2),
            ConvBlock(w * 4, w * 4, k=3),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3)
        self.age_head = nn.Linear(w * 4, 1)
        self.sex_head = nn.Linear(w * 4, 1)

    def forward(self, x):
        h = self.pool(self.body(self.stem(x))).squeeze(-1)
        h = self.drop(h)
        return self.age_head(h).squeeze(-1), self.sex_head(h).squeeze(-1)


if __name__ == "__main__":
    m = ECGNet()
    n = sum(p.numel() for p in m.parameters())
    a, s = m(torch.randn(4, 1, 1000))
    print(f"params={n:,}  age={tuple(a.shape)}  sex={tuple(s.shape)}")
