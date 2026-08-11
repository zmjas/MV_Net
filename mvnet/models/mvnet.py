from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import BiMambaSequence, ConvNormAct, ResidualBlock, TokenProjection3D, UpBlock


@dataclass
class PathOutput:
    logits: torch.Tensor
    views: List[torch.Tensor]
    descriptors: Dict[str, torch.Tensor]
    relations: torch.Tensor
    fused: torch.Tensor


class FullModalityStem(nn.Module):
    """Full-modality encoder input used by the teacher path."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(in_channels, out_channels),
            ResidualBlock(out_channels),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        return self.net(x)


class MaskedModalityStem(nn.Module):
    """Independent modality encoding and normalized token aggregation.

    This implements Eqs. (1)-(3).  Features from unavailable inputs are
    explicitly removed after their modality-specific stem, and the sum is
    normalized by the number of available modalities.
    """

    def __init__(
        self,
        num_modalities: int,
        out_channels: int,
        token_grid: Sequence[int],
        token_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.stems = nn.ModuleList(
            [
                nn.Sequential(
                    ConvNormAct(1, out_channels),
                    ResidualBlock(out_channels),
                )
                for _ in range(self.num_modalities)
            ]
        )
        self.projection = TokenProjection3D(
            out_channels,
            token_grid=token_grid,
            heads=token_heads,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.num_modalities or mask.shape[1] != self.num_modalities:
            raise ValueError("Input channel count and modality-mask length must match the model.")
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one available modality.")
        features = torch.stack(
            [stem(x[:, index : index + 1]) for index, stem in enumerate(self.stems)],
            dim=1,
        )
        weights = mask.to(dtype=features.dtype).view(mask.shape[0], mask.shape[1], 1, 1, 1, 1)
        aggregated = (features * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.projection(aggregated)


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        stem_kind: str,
        token_grid: Sequence[int],
        token_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        if stem_kind == "full":
            self.stem = FullModalityStem(in_channels, c1)
        elif stem_kind == "missing":
            self.stem = MaskedModalityStem(
                in_channels,
                c1,
                token_grid=token_grid,
                token_heads=token_heads,
                dropout=dropout,
            )
        else:
            raise ValueError("stem_kind must be 'full' or 'missing'")
        self.level1 = nn.Sequential(ResidualBlock(c1), ResidualBlock(c1))
        self.down2 = ConvNormAct(c1, c2, stride=2)
        self.level2 = nn.Sequential(ResidualBlock(c2), ResidualBlock(c2))
        self.down3 = ConvNormAct(c2, c3, stride=2)
        self.level3 = nn.Sequential(ResidualBlock(c3), ResidualBlock(c3))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        level1 = self.level1(self.stem(x, mask))
        level2 = self.level2(self.down2(level1))
        level3 = self.level3(self.down3(level2))
        return level3, [level1, level2]


class MultiViewGlobalAlignment(nn.Module):
    """One anatomical branch of MGAM (Eqs. 4-6)."""

    def __init__(
        self,
        channels: int,
        axis: str,
        sequence_depth: int,
        mamba_backend: str,
        dropout: float,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
    ) -> None:
        super().__init__()
        self.axis = axis
        if axis == "d":
            kernel, padding = (1, 3, 3), (0, 1, 1)
        elif axis == "h":
            kernel, padding = (3, 1, 3), (1, 0, 1)
        elif axis == "w":
            kernel, padding = (3, 3, 1), (1, 1, 0)
        else:
            raise ValueError("axis must be one of d, h, w")
        self.local = nn.Sequential(
            ConvNormAct(channels, channels, kernel_size=kernel, padding=padding),
            ResidualBlock(channels, kernel_size=kernel, padding=padding),
        )
        self.sequence = BiMambaSequence(
            channels,
            depth=sequence_depth,
            backend=mamba_backend,
            dropout=dropout,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )
        self.descriptor_gate = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )
        self.out = ConvNormAct(channels, channels, kernel_size=1, padding=0)

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        if self.axis == "d":
            return x.mean(dim=(3, 4)).transpose(1, 2)
        if self.axis == "h":
            return x.mean(dim=(2, 4)).transpose(1, 2)
        return x.mean(dim=(2, 3)).transpose(1, 2)

    def _broadcast(self, descriptor: torch.Tensor, spatial: Sequence[int]) -> torch.Tensor:
        batch, _, channels = descriptor.shape
        depth, height, width = spatial
        gate = self.descriptor_gate(descriptor).transpose(1, 2)
        if self.axis == "d":
            return gate.reshape(batch, channels, depth, 1, 1)
        if self.axis == "h":
            return gate.reshape(batch, channels, 1, height, 1)
        return gate.reshape(batch, channels, 1, 1, width)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        local = self.local(x)
        descriptor = self.sequence(self._descriptor(local))
        globally_conditioned = local * (1.0 + self._broadcast(descriptor, local.shape[2:]))
        return self.out(globally_conditioned), descriptor


class GlobalAwareRelationshipAlignment(nn.Module):
    """Cross-view relationship modeling and fusion (GRAM, Eqs. 8-13)."""

    def __init__(
        self,
        channels: int,
        semantic_dim: int,
        relation_grid: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.relation_grid = tuple(int(value) for value in relation_grid)
        self.relation_projection = nn.Linear(channels, semantic_dim, bias=False)
        self.value_projection = nn.Linear(channels, channels, bias=False)
        self.recovery = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
        )
        self.reduce = nn.Conv3d(channels * 3, channels, kernel_size=1, bias=False)
        self.scale = semantic_dim ** -0.5

    def forward(self, views: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        if len(views) != 3:
            raise ValueError("GRAM expects axial, coronal, and sagittal views.")
        pooled = [F.adaptive_avg_pool3d(view, self.relation_grid) for view in views]
        tokens = [feature.flatten(2).transpose(1, 2) for feature in pooled]
        embeddings = [self.relation_projection(token) for token in tokens]
        values = [self.value_projection(token) for token in tokens]

        enhanced_views: List[torch.Tensor] = []
        relation_queries: List[torch.Tensor] = []
        for query_index in range(3):
            query = embeddings[query_index]
            relation_sources: List[torch.Tensor] = []
            aggregate = torch.zeros_like(values[query_index])
            for source_embedding, source_value in zip(embeddings, values):
                scores = torch.matmul(query, source_embedding.transpose(-2, -1)) * self.scale
                relation = torch.softmax(scores, dim=-1)
                relation_sources.append(relation)
                aggregate = aggregate + torch.matmul(relation, source_value)
            recovered = self.recovery(aggregate)
            batch, _, channels = recovered.shape
            depth, height, width = self.relation_grid
            recovered = recovered.transpose(1, 2).reshape(batch, channels, depth, height, width)
            recovered = F.interpolate(
                recovered,
                size=views[query_index].shape[2:],
                mode="trilinear",
                align_corners=False,
            )
            enhanced_views.append(views[query_index] + recovered)
            relation_queries.append(torch.stack(relation_sources, dim=1))

        # [B, query_view=3, source_view=3, query_position=Q, source_position=Q]
        relations = torch.stack(relation_queries, dim=1)
        fused = self.reduce(torch.cat(enhanced_views, dim=1))
        return fused, enhanced_views, relations


class Decoder(nn.Module):
    def __init__(self, base_channels: int, num_classes: int) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.head = nn.Conv3d(c1, num_classes, kernel_size=1)

    def forward(self, bottleneck: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        level1, level2 = skips
        x = self.up2(bottleneck, level2)
        x = self.up1(x, level1)
        return self.head(x)


class MVNetPath(nn.Module):
    def __init__(
        self,
        path_kind: str,
        in_channels: int,
        num_classes: int,
        base_channels: int,
        token_grid: Sequence[int],
        token_heads: int,
        sequence_depth: int,
        semantic_dim: int,
        relation_grid: Sequence[int],
        mamba_backend: str,
        dropout: float,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
    ) -> None:
        super().__init__()
        bottleneck_channels = base_channels * 4
        self.encoder = Encoder(
            in_channels,
            base_channels,
            stem_kind=path_kind,
            token_grid=token_grid,
            token_heads=token_heads,
            dropout=dropout,
        )
        branch_args = dict(
            channels=bottleneck_channels,
            sequence_depth=sequence_depth,
            mamba_backend=mamba_backend,
            dropout=dropout,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
        )
        self.branches = nn.ModuleDict(
            {
                "d": MultiViewGlobalAlignment(axis="d", **branch_args),
                "h": MultiViewGlobalAlignment(axis="h", **branch_args),
                "w": MultiViewGlobalAlignment(axis="w", **branch_args),
            }
        )
        self.gram = GlobalAwareRelationshipAlignment(
            bottleneck_channels,
            semantic_dim=semantic_dim,
            relation_grid=relation_grid,
            dropout=dropout,
        )
        self.decoder = Decoder(base_channels, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> PathOutput:
        bottleneck, skips = self.encoder(x, mask)
        branch_outputs: Dict[str, torch.Tensor] = {}
        descriptors: Dict[str, torch.Tensor] = {}
        for axis, branch in self.branches.items():
            branch_outputs[axis], descriptors[axis] = branch(bottleneck)
        views = [branch_outputs["d"], branch_outputs["h"], branch_outputs["w"]]
        fused, enhanced_views, relations = self.gram(views)
        logits = self.decoder(fused, skips)
        return PathOutput(
            logits=logits,
            views=enhanced_views,
            descriptors=descriptors,
            relations=relations,
            fused=fused,
        )


class MVNet(nn.Module):
    """Full-modality teacher and masked-modality student MV-Net paths."""

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 16,
        token_grid: Sequence[int] = (8, 8, 8),
        token_heads: int = 4,
        sequence_depth: int = 24,
        semantic_dim: int = 64,
        relation_grid: Sequence[int] = (8, 8, 8),
        mamba_backend: str = "mamba",
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        common = dict(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            token_grid=token_grid,
            token_heads=token_heads,
            sequence_depth=sequence_depth,
            semantic_dim=semantic_dim,
            relation_grid=relation_grid,
            mamba_backend=mamba_backend,
            dropout=dropout,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
        )
        self.full_path = MVNetPath(path_kind="full", **common)
        self.missing_path = MVNetPath(path_kind="missing", **common)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Dict[str, PathOutput]:
        if x.ndim != 5:
            raise ValueError("MV-Net input must have shape [B, 4, D, H, W].")
        if mask.ndim != 2:
            raise ValueError("Modality mask must have shape [B, 4].")
        mask = mask.bool()
        full_mask = torch.ones_like(mask, dtype=torch.bool, device=x.device)
        missing_input = x * mask.to(dtype=x.dtype).view(mask.shape[0], mask.shape[1], 1, 1, 1)
        return {
            "full": self.full_path(x, full_mask),
            "missing": self.missing_path(missing_input, mask),
        }

    def predict_missing(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Run only the missing-modality path for validation or inference."""
        mask = mask.bool()
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one available modality.")
        missing_input = x * mask.to(dtype=x.dtype).view(mask.shape[0], mask.shape[1], 1, 1, 1)
        return self.missing_path(missing_input, mask).logits
