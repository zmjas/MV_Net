from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .settings import (
    INCLUDE_BACKGROUND,
    LAMBDA_CTX,
    LAMBDA_RECT,
    LAMBDA_SCL,
    RECT_THRESHOLD,
    RECT_WEIGHT,
)


def one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    if target.ndim == 5:
        return target.float()
    return F.one_hot(target.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    include_background: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    target_one_hot = one_hot(target, logits.shape[1]).to(logits.device)
    if not include_background:
        probabilities = probabilities[:, 1:]
        target_one_hot = target_one_hot[:, 1:]
    dimensions = (0, 2, 3, 4)
    intersection = torch.sum(probabilities * target_one_hot, dim=dimensions)
    denominator = torch.sum(probabilities + target_one_hot, dim=dimensions)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def descriptor_consistency(
    student: Dict[str, torch.Tensor],
    teacher: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Global descriptor alignment L_ctx from Eq. (7)."""
    return sum(
        F.mse_loss(student[axis], teacher[axis].detach())
        for axis in ("d", "h", "w")
    )


def relationship_kl(
    student_relations: torch.Tensor,
    teacher_relations: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Teacher-to-student KL over every GRAM relationship row (Eq. 11)."""
    student_log = student_relations.clamp_min(eps).log()
    teacher = teacher_relations.detach().clamp_min(eps)
    row_kl = F.kl_div(student_log, teacher, reduction="none").sum(dim=-1)
    return row_kl.mean()


def disagreement_aware_correction(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    threshold: float = 0.85,
    correction_weight: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """DCCM exactly following Eqs. (14)-(15).

    A voxel receives weight ``omega`` only when teacher and student class
    predictions disagree and the full-modality teacher's top-class probability
    exceeds ``tau``.  All other voxels retain unit-weight soft supervision.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("rect_threshold must lie in [0, 1].")
    if float(correction_weight) < 1.0:
        raise ValueError("rect_weight must be at least 1.")

    teacher_probabilities = torch.softmax(teacher_logits.detach(), dim=1)
    teacher_confidence, teacher_prediction = teacher_probabilities.max(dim=1)
    student_prediction = student_logits.detach().argmax(dim=1)
    disagreement = student_prediction.ne(teacher_prediction)
    rectification_mask = disagreement & teacher_confidence.gt(float(threshold))

    voxel_cross_entropy = -(
        teacher_probabilities * F.log_softmax(student_logits, dim=1)
    ).sum(dim=1)
    weights = 1.0 + (float(correction_weight) - 1.0) * rectification_mask.to(
        voxel_cross_entropy.dtype
    )
    loss = (weights * voxel_cross_entropy).mean()
    statistics = {
        "rect_mask_ratio": rectification_mask.float().mean(),
        "teacher_confidence": teacher_confidence.mean(),
        "prediction_disagreement": disagreement.float().mean(),
        "rect_mean_weight": weights.mean(),
    }
    return loss, statistics


def mvnet_loss(
    outputs: Dict[str, object],
    target: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    full = outputs["full"]
    missing = outputs["missing"]

    full_segmentation = dice_loss(
        full.logits,
        target,
        include_background=INCLUDE_BACKGROUND,
    )
    missing_segmentation = dice_loss(
        missing.logits,
        target,
        include_background=INCLUDE_BACKGROUND,
    )
    segmentation = full_segmentation + missing_segmentation
    context = descriptor_consistency(missing.descriptors, full.descriptors)
    relationship = relationship_kl(missing.relations, full.relations)
    rectification, rectification_statistics = disagreement_aware_correction(
        missing.logits,
        full.logits,
        threshold=RECT_THRESHOLD,
        correction_weight=RECT_WEIGHT,
    )

    total = (
        segmentation
        + LAMBDA_CTX * context
        + LAMBDA_SCL * relationship
        + LAMBDA_RECT * rectification
    )
    values = {
        "loss": float(total.detach().cpu()),
        "seg": float(segmentation.detach().cpu()),
        "seg_full": float(full_segmentation.detach().cpu()),
        "seg_missing": float(missing_segmentation.detach().cpu()),
        "ctx": float(context.detach().cpu()),
        "scl": float(relationship.detach().cpu()),
        "rect": float(rectification.detach().cpu()),
    }
    values.update(
        {key: float(value.detach().cpu()) for key, value in rectification_statistics.items()}
    )
    return total, values
