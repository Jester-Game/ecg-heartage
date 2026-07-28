"""Additional architectures, kept separate from model.py so the original ECGNet and every
checkpoint trained with it stay loadable.

Motivation: the first baseline (ECGNet, 133k params, 6 conv layers, 32x total downsampling)
reached val age MAE 9.81 and sex AUC 0.751, and its best epoch landed at 13-21 of 40, which
means it converges then overfits. Published PTB-XL benchmarks (Strodthoff et al., IEEE JBHI 2021)
find residual 1D networks clearly outperform plain stacked CNNs on this dataset, so the obvious
next step is depth with residual connections and less aggressive pooling.

Selection is by name through ARCHITECTURES so the trainer can sweep over them.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model import ECGNet  # re-exported so the registry can offer the original


class SqueezeExcite(nn.Module):
    """Channel attention. Cheap, and it consistently helps on 1D biosignals because different
    channels end up tuned to different waveform components (P wave, QRS, T wave)."""

    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, max(c // r, 4)), nn.ReLU(inplace=True),
            nn.Linear(max(c // r, 4), c), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x.mean(dim=-1))
        return x * w.unsqueeze(-1)


class ResBlock1d(nn.Module):
    """Pre-activation residual block. Pre-activation keeps the identity path clean, which makes
    deeper stacks trainable without careful warmup."""

    def __init__(self, c_in: int, c_out: int, k: int = 7, stride: int = 1,
                 dropout: float = 0.1, se: bool = True):
        super().__init__()
        pad = k // 2
        self.bn1 = nn.BatchNorm1d(c_in)
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=pad, bias=False)
        self.se = SqueezeExcite(c_out) if se else nn.Identity()
        self.short = (
            nn.Identity() if (stride == 1 and c_in == c_out)
            else nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.act(self.bn1(x))
        s = self.short(h)
        h = self.conv1(h)
        h = self.drop(self.act(self.bn2(h)))
        h = self.conv2(h)
        return self.se(h) + s


class ECGResNet(nn.Module):
    """Residual 1D CNN for (B, 1, 1000) lead-I input.

    Total downsampling is 16x rather than ECGNet's 32x, leaving 62 timesteps before pooling.
    Keeping more temporal resolution matters here because sex and age cues live in fine QRS and
    T-wave morphology, which heavy pooling smears.

    The head concatenates average and max pooling: average captures the typical beat, max
    captures the most extreme deflection, and the two carry different information for morphology.
    """

    def __init__(self, width: int = 32, blocks: tuple[int, ...] = (2, 2, 2, 2),
                 dropout: float = 0.2, se: bool = True):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv1d(1, w, 15, padding=7, bias=False),
            nn.BatchNorm1d(w),
            nn.ReLU(inplace=True),
        )
        chans = [w, w * 2, w * 4, w * 8]
        layers, c_prev = [], w
        for stage, (c, n) in enumerate(zip(chans, blocks)):
            for i in range(n):
                # Downsample once at the start of each stage after the first.
                stride = 2 if (i == 0 and stage > 0) else 1
                layers.append(ResBlock1d(c_prev, c, stride=stride, dropout=dropout, se=se))
                c_prev = c
        # One extra stride-2 at the front so the network is not doing full-resolution convs
        # over 1000 samples at every early layer, which is wasteful without adding much.
        self.pre_pool = nn.MaxPool1d(2)
        self.body = nn.Sequential(*layers)
        self.norm = nn.Sequential(nn.BatchNorm1d(c_prev), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        feat = c_prev * 2  # avg + max concat
        self.age_head = nn.Linear(feat, 1)
        self.sex_head = nn.Linear(feat, 1)

    def forward(self, x):
        h = self.body(self.pre_pool(self.stem(x)))
        h = self.norm(h)
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        h = self.drop(h)
        return self.age_head(h).squeeze(-1), self.sex_head(h).squeeze(-1)


def build(arch: str, width: int = 32, **kw) -> nn.Module:
    if arch == "ecgnet":
        return ECGNet(width=width)
    if arch == "resnet":
        return ECGResNet(width=width, **kw)
    if arch == "resnet_deep":
        return ECGResNet(width=width, blocks=(3, 4, 6, 3), **kw)
    raise ValueError(f"unknown arch {arch!r}; choose from {list(ARCHITECTURES)}")


ARCHITECTURES = ("ecgnet", "resnet", "resnet_deep")


if __name__ == "__main__":
    x = torch.randn(4, 1, 1000)
    for a in ARCHITECTURES:
        m = build(a, width=32)
        age, sex = m(x)
        n = sum(p.numel() for p in m.parameters())
        print(f"{a:12s} params={n:>10,}  age={tuple(age.shape)} sex={tuple(sex.shape)}")
