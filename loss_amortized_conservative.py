from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConservativeAmortizedSentenceImportanceLoss(nn.Module):
    """Amortized student loss with a frozen LOO teacher and legacy margins.

    This loss is intentionally conservative:
    - teacher deltas come from a fixed legacy leave-one-out scorer,
    - answerable chunks keep the original absolute delta constraints,
    - clue-free chunks still anchor all deltas near zero.
    """

    def __init__(
        self,
        m1: float = 0.4,
        m2: float = 0.4,
        m3: float = 0.02,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        distill_weight: float = 1.0,
        no_answer_zero_weight: float = 1.0,
        bce_weight: float = 0.75,
        bce_pos_weight: float = 6.0,
        distill_on_unanswerable: bool = False,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction type: {reduction}")

        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.distill_weight = distill_weight
        self.no_answer_zero_weight = no_answer_zero_weight
        self.bce_weight = bce_weight
        self.distill_on_unanswerable = distill_on_unanswerable
        self.reduction = reduction
        self.register_buffer(
            "bce_pos_weight",
            torch.tensor([bce_pos_weight], dtype=torch.float32),
        )

    def _doc_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.bce_pos_weight.to(logits.device, dtype=logits.dtype),
            reduction="mean",
        )

    def _build_teacher_targets(
        self,
        example_id: int,
        sentence_deltas: torch.Tensor,
        teacher_scores: torch.Tensor,
        teacher_origin_ids: torch.Tensor,
        teacher_context_indices: torch.Tensor,
    ):
        teacher_mask = teacher_origin_ids == example_id
        if not teacher_mask.any():
            return torch.zeros_like(sentence_deltas), torch.zeros_like(sentence_deltas, dtype=torch.bool)

        ex_teacher_scores = teacher_scores[teacher_mask]
        ex_context_indices = teacher_context_indices[teacher_mask]

        p0_mask = ex_context_indices == 0
        if not p0_mask.any():
            return torch.zeros_like(sentence_deltas), torch.zeros_like(sentence_deltas, dtype=torch.bool)

        p0 = ex_teacher_scores[p0_mask][0]
        teacher_deltas = torch.zeros_like(sentence_deltas)
        supervision_mask = torch.zeros_like(sentence_deltas, dtype=torch.bool)

        for score, context_idx in zip(ex_teacher_scores, ex_context_indices):
            if context_idx.item() <= 0:
                continue
            sent_idx = context_idx.item() - 1
            if 0 <= sent_idx < sentence_deltas.numel():
                teacher_deltas[sent_idx] = p0 - score
                supervision_mask[sent_idx] = True

        return teacher_deltas, supervision_mask

    def _distill_loss(
        self,
        pred_deltas: torch.Tensor,
        teacher_deltas: torch.Tensor,
        supervision_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not supervision_mask.any():
            return torch.tensor(0.0, device=pred_deltas.device)

        return F.smooth_l1_loss(
            pred_deltas[supervision_mask],
            teacher_deltas[supervision_mask],
            reduction="mean",
        )

    def _answerable_loss(
        self,
        pred_chunk_logit: torch.Tensor,
        pred_deltas: torch.Tensor,
        teacher_deltas: torch.Tensor,
        supervision_mask: torch.Tensor,
        crit_mask: torch.Tensor,
        noncrit_mask: torch.Tensor,
    ) -> torch.Tensor:
        doc_bce = self._doc_bce(pred_chunk_logit, torch.ones_like(pred_chunk_logit))
        distill_loss = self._distill_loss(pred_deltas, teacher_deltas, supervision_mask)

        crit_deltas = pred_deltas[crit_mask]
        noncrit_deltas = pred_deltas[noncrit_mask]

        ranking_loss = torch.tensor(0.0, device=pred_deltas.device)
        if crit_deltas.numel() > 0 and noncrit_deltas.numel() > 0:
            diffs = crit_deltas.unsqueeze(1) - noncrit_deltas.unsqueeze(0)
            ranking_loss = torch.relu(self.m1 - diffs).sum()

        critical_loss = torch.tensor(0.0, device=pred_deltas.device)
        if crit_deltas.numel() > 0:
            critical_loss = torch.relu(self.m2 - crit_deltas).sum()

        noncritical_loss = torch.tensor(0.0, device=pred_deltas.device)
        if noncrit_deltas.numel() > 0:
            noncritical_loss = torch.relu(noncrit_deltas + self.m3).sum()

        return (
            self.distill_weight * distill_loss
            + self.alpha * ranking_loss
            + self.beta * critical_loss
            + self.gamma * noncritical_loss
            + self.bce_weight * doc_bce
        )

    def _unanswerable_loss(
        self,
        pred_chunk_logit: torch.Tensor,
        pred_deltas: torch.Tensor,
        teacher_deltas: torch.Tensor,
        supervision_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        doc_bce = self._doc_bce(pred_chunk_logit, torch.zeros_like(pred_chunk_logit))

        zero_anchor_loss = torch.tensor(0.0, device=pred_deltas.device)
        if valid_mask.any():
            zero_anchor_loss = F.smooth_l1_loss(
                pred_deltas[valid_mask],
                torch.zeros_like(pred_deltas[valid_mask]),
                reduction="sum",
            )

        distill_loss = torch.tensor(0.0, device=pred_deltas.device)
        if self.distill_on_unanswerable:
            distill_loss = self._distill_loss(pred_deltas, teacher_deltas, supervision_mask)

        return (
            self.distill_weight * distill_loss
            + self.no_answer_zero_weight * zero_anchor_loss
            + self.bce_weight * doc_bce
        )

    def forward(
        self,
        student_chunk_logits: torch.Tensor,
        student_sentence_deltas: torch.Tensor,
        sentence_valid_mask: torch.Tensor,
        sentence_labels: torch.Tensor,
        doc_labels: torch.Tensor,
        example_ids: torch.Tensor,
        teacher_scores: torch.Tensor,
        teacher_origin_ids: torch.Tensor,
        teacher_context_indices: torch.Tensor,
        example_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = student_chunk_logits.device
        teacher_scores = teacher_scores.to(device=device, dtype=student_chunk_logits.dtype)
        teacher_origin_ids = teacher_origin_ids.to(device)
        teacher_context_indices = teacher_context_indices.to(device)
        doc_labels = doc_labels.to(device=device, dtype=student_chunk_logits.dtype)

        per_example_losses: List[torch.Tensor] = []

        for row_idx in range(student_chunk_logits.size(0)):
            example_id = int(example_ids[row_idx].item())
            pred_chunk_logit = student_chunk_logits[row_idx : row_idx + 1]
            pred_deltas = student_sentence_deltas[row_idx]
            labels = sentence_labels[row_idx].to(device)
            valid_mask = sentence_valid_mask[row_idx].to(device) & (labels >= 0)
            doc_target = doc_labels[row_idx : row_idx + 1]

            teacher_deltas, supervision_mask = self._build_teacher_targets(
                example_id=example_id,
                sentence_deltas=pred_deltas,
                teacher_scores=teacher_scores,
                teacher_origin_ids=teacher_origin_ids,
                teacher_context_indices=teacher_context_indices,
            )

            supervision_mask = supervision_mask & valid_mask
            crit_mask = valid_mask & (labels == 1)
            noncrit_mask = valid_mask & (labels == 0)

            if doc_target.item() > 0.0:
                example_loss = self._answerable_loss(
                    pred_chunk_logit=pred_chunk_logit,
                    pred_deltas=pred_deltas,
                    teacher_deltas=teacher_deltas,
                    supervision_mask=supervision_mask,
                    crit_mask=crit_mask,
                    noncrit_mask=noncrit_mask,
                )
            else:
                example_loss = self._unanswerable_loss(
                    pred_chunk_logit=pred_chunk_logit,
                    pred_deltas=pred_deltas,
                    teacher_deltas=teacher_deltas,
                    supervision_mask=supervision_mask,
                    valid_mask=valid_mask,
                )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = torch.stack(per_example_losses)
        weights = None
        if example_weights is not None:
            weights = example_weights.to(device=device, dtype=losses.dtype)
            if weights.ndim != 1 or weights.numel() != losses.numel():
                raise ValueError(
                    f"example_weights shape {tuple(weights.shape)} does not match per-example losses {tuple(losses.shape)}."
                )
            if torch.any(weights < 0):
                raise ValueError("example_weights must be non-negative.")

        if self.reduction == "mean":
            if weights is not None:
                return (losses * weights).sum() / weights.sum().clamp_min(1e-8)
            return losses.mean()
        if self.reduction == "sum":
            if weights is not None:
                return (losses * weights).sum()
            return losses.sum()
        if weights is not None:
            return losses * weights
        return losses
