"""Section 3.2 marginal-contrastive objective and the independent BCE ablation."""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class AmortizedSentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        rank_margin: float = 0.35,
        rank_weight: float = 1.5,
        zero_anchor_weight: float = 1.0,
        distill_weight: float = 1.0,
        bce_weight: float = 0.6,
        reduction: str = "mean",
        doc_pos_weight: float = 5.0,
    ):
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction type: {reduction}")

        self.rank_margin = rank_margin
        self.rank_weight = rank_weight
        self.zero_anchor_weight = zero_anchor_weight
        self.distill_weight = distill_weight
        self.bce_weight = bce_weight
        self.reduction = reduction
        self.register_buffer(
            "doc_pos_weight", torch.tensor([doc_pos_weight], dtype=torch.float32)
        )

    def _doc_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.doc_pos_weight.to(logits.device),
            reduction="mean",
        )

    def _zero_anchor(self, deltas: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(
            deltas,
            torch.zeros_like(deltas),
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
            raise ValueError("Missing counterfactual scores for this example")

        ex_teacher_scores = teacher_scores[teacher_mask]
        ex_context_indices = teacher_context_indices[teacher_mask]

        p0_mask = ex_context_indices == 0
        if p0_mask.sum().item() != 1:
            raise ValueError("Expected exactly one full-context score per example")
        if len(ex_context_indices.unique()) != len(ex_context_indices):
            raise ValueError("Duplicate counterfactual sentence index")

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
    ) -> torch.Tensor:
        device = student_chunk_logits.device
        teacher_scores = teacher_scores.detach().to(device)
        if not torch.isfinite(teacher_scores).all():
            raise ValueError("Nonfinite counterfactual scores")
        if len(example_ids.unique()) != len(example_ids):
            raise ValueError("Duplicate example IDs in a batch")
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

            if not torch.equal(supervision_mask & valid_mask, valid_mask):
                raise ValueError("Missing leave-one-out targets for visible sentences")
            supervision_mask = supervision_mask & valid_mask
            crit_mask = valid_mask & (labels == 1)
            noncrit_mask = valid_mask & (labels == 0)

            doc_bce = self._doc_bce(pred_chunk_logit, doc_target)

            distill_loss = torch.tensor(0.0, device=device)
            if supervision_mask.any():
                distill_loss = F.smooth_l1_loss(
                    pred_deltas[supervision_mask],
                    teacher_deltas[supervision_mask],
                    reduction="mean",
                )

            rank_loss = torch.tensor(0.0, device=device)
            if crit_mask.any() and noncrit_mask.any():
                diffs = pred_deltas[crit_mask].unsqueeze(1) - pred_deltas[
                    noncrit_mask
                ].unsqueeze(0)
                rank_loss = torch.relu(self.rank_margin - diffs).mean()

            zero_anchor_mask = valid_mask if doc_target.item() == 0.0 else noncrit_mask
            zero_anchor_loss = torch.tensor(0.0, device=device)
            if zero_anchor_mask.any():
                zero_anchor_loss = self._zero_anchor(pred_deltas[zero_anchor_mask])

            example_loss = (
                self.distill_weight * distill_loss
                + self.rank_weight * rank_loss
                + self.zero_anchor_weight * zero_anchor_loss
                + self.bce_weight * doc_bce
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = torch.stack(per_example_losses)
        if self.reduction == "sum":
            return losses.sum()
        return losses.mean() if self.reduction == "mean" else losses


class BinarySentenceClassificationLoss(nn.Module):
    """Independent sentence BCE ablation; no marginal targets or count penalty."""

    def __init__(self, sentence_pos_weight=1.0):
        super().__init__()
        if sentence_pos_weight <= 0:
            raise ValueError("sentence_pos_weight must be positive")
        self.register_buffer("sentence_pos_weight", torch.tensor([sentence_pos_weight]))

    def forward(
        self,
        student_chunk_logits,
        student_sentence_deltas,
        sentence_valid_mask,
        sentence_labels,
        doc_labels,
        example_ids,
        teacher_scores=None,
        teacher_origin_ids=None,
        teacher_context_indices=None,
    ):
        labels = sentence_labels.to(student_sentence_deltas.device)
        losses = []
        for scores, valid, target in zip(
            student_sentence_deltas, sentence_valid_mask, labels
        ):
            valid = valid & (target >= 0)
            if not valid.any():
                raise ValueError("Binary training requires visible sentences")
            losses.append(
                F.binary_cross_entropy_with_logits(
                    scores[valid],
                    target[valid].float(),
                    pos_weight=self.sentence_pos_weight.to(scores.device),
                )
            )
        return torch.stack(losses).mean()
