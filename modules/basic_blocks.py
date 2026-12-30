import torch
import torch.nn as nn
from typing import Optional


# ============================================================
# Basic blocks
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, groups: int = 1):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, groups=groups)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels, kernel_size=3, dilation=dilation),
            nn.Dropout(dropout),
            ConvBlock(channels, channels, kernel_size=3, dilation=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bottleneck_ch: Optional[int] = None):
        super().__init__()
        mid = bottleneck_ch or max(out_ch // 4, 8)
        self.pre = nn.Conv1d(in_ch, mid, kernel_size=1)
        branch_out = out_ch // 4

        self.b1 = ConvBlock(mid, branch_out, kernel_size=3)
        self.b2 = ConvBlock(mid, branch_out, kernel_size=5)
        self.b3 = ConvBlock(mid, branch_out, kernel_size=7)
        self.b4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            ConvBlock(in_ch, branch_out, kernel_size=1),
        )
        self.post = ConvBlock(branch_out * 4, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = self.pre(x)
        y = torch.cat([self.b1(xp), self.b2(xp), self.b3(xp), self.b4(x)], dim=1)
        return self.post(y)


