from __future__ import annotations

from .models import MVNet
from .settings import (
    BASE_CHANNELS,
    DROPOUT,
    IN_CHANNELS,
    MAMBA_BACKEND,
    MAMBA_D_CONV,
    MAMBA_D_STATE,
    MAMBA_EXPAND,
    NUM_CLASSES,
    RELATION_GRID,
    SEMANTIC_DIM,
    SEQUENCE_DEPTH,
    TOKEN_GRID,
    TOKEN_HEADS,
)


def build_model() -> MVNet:
    return MVNet(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        base_channels=BASE_CHANNELS,
        token_grid=TOKEN_GRID,
        token_heads=TOKEN_HEADS,
        sequence_depth=SEQUENCE_DEPTH,
        semantic_dim=SEMANTIC_DIM,
        relation_grid=RELATION_GRID,
        mamba_backend=MAMBA_BACKEND,
        mamba_d_state=MAMBA_D_STATE,
        mamba_d_conv=MAMBA_D_CONV,
        mamba_expand=MAMBA_EXPAND,
        dropout=DROPOUT,
    )
