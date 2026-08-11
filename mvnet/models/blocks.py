from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride=1,
        padding=1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size=3, padding=1) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, kernel_size, padding=padding)
        self.conv2 = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size, padding=padding, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = ConvNormAct(in_channels, out_channels, kernel_size=1, padding=0)
        self.fuse = nn.Sequential(
            ConvNormAct(out_channels + skip_channels, out_channels),
            ResidualBlock(out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.fuse(torch.cat([self.proj(x), skip], dim=1))


class TokenProjection3D(nn.Module):
    """MSA/MLP projection of the mask-normalized modality tokens (Eq. 3).

    The optional adaptive grid keeps attention tractable for 128^3 inputs.  It
    changes only the numerical realization, not the residual MSA/MLP topology.
    """

    def __init__(
        self,
        channels: int,
        token_grid: Sequence[int],
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by token attention heads")
        self.token_grid = tuple(int(value) for value in token_grid)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_size = x.shape[2:]
        pooled = F.adaptive_avg_pool3d(x, self.token_grid)
        batch, channels, depth, height, width = pooled.shape
        base_tokens = pooled.flatten(2).transpose(1, 2)
        tokens = base_tokens
        normed = self.norm1(tokens)
        attention, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attention
        tokens = tokens + self.mlp(self.norm2(tokens))
        residual = (tokens - base_tokens).transpose(1, 2).reshape(
            batch, channels, depth, height, width
        )
        residual = F.interpolate(residual, size=spatial_size, mode="trilinear", align_corners=False)
        return x + residual


class TorchBiSSMBlock(nn.Module):
    """Portable diagonal bidirectional SSM used only as a debug backend."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2)
        self.a_log_forward = nn.Parameter(torch.zeros(dim))
        self.a_log_backward = nn.Parameter(torch.zeros(dim))
        self.b_forward = nn.Parameter(torch.ones(dim))
        self.b_backward = nn.Parameter(torch.ones(dim))
        self.c_forward = nn.Parameter(torch.ones(dim))
        self.c_backward = nn.Parameter(torch.ones(dim))
        self.skip = nn.Parameter(torch.ones(dim))
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _scan(
        data: torch.Tensor,
        a_log: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
    ) -> torch.Tensor:
        decay = torch.exp(-F.softplus(a_log)).view(1, -1)
        input_gain = (1.0 - decay) * b.view(1, -1)
        state = torch.zeros_like(data[:, 0])
        outputs = []
        for step in data.unbind(dim=1):
            state = decay * state + input_gain * step
            outputs.append(c.view(1, -1) * state)
        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        forward = self._scan(data, self.a_log_forward, self.b_forward, self.c_forward)
        reversed_data = torch.flip(data, dims=[1])
        backward = self._scan(
            reversed_data,
            self.a_log_backward,
            self.b_backward,
            self.c_backward,
        )
        backward = torch.flip(backward, dims=[1])
        mixed = (forward + backward + self.skip.view(1, 1, -1) * data) * F.silu(gate)
        return x + self.dropout(self.out_proj(mixed))


class RealBiMambaBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dropout: float = 0.0,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except Exception as exc:
            raise ImportError(
                "model.mamba_backend is 'mamba', but mamba-ssm is unavailable. "
                "Install causal-conv1d and mamba-ssm, or use torch_ssm for debugging."
            ) from exc
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2)
        self.forward_mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.backward_mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        forward = self.forward_mamba(data)
        backward = torch.flip(self.backward_mamba(torch.flip(data, dims=[1])), dims=[1])
        mixed = (forward + backward) * F.silu(gate)
        return x + self.dropout(self.out_proj(mixed))


class BiMambaSequence(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        backend: str = "mamba",
        dropout: float = 0.0,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        if backend not in {"mamba", "torch_ssm"}:
            raise ValueError("mamba_backend must be 'mamba' or 'torch_ssm'")
        block_type = RealBiMambaBlock if backend == "mamba" else TorchBiSSMBlock
        block_kwargs = (
            {"d_state": d_state, "d_conv": d_conv, "expand": expand}
            if backend == "mamba"
            else {}
        )
        self.blocks = nn.ModuleList(
            [block_type(dim, dropout=dropout, **block_kwargs) for _ in range(int(depth))]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
