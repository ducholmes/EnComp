from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class AmortizedSentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.3,
        m2: float = 0.2,
        m3: float = 0.06,
        alpha: float = 1.5,
        beta: float = 2.0,
        gamma: float = 0.4,
        distill_weight: float = 1.0,
        bce_weight: float = 0.75,
        clue_free_calibration_weight: float = 0.25,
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
        self.bce_weight = bce_weight
        self.clue_free_calibration_weight = clue_free_calibration_weight
        self.reduction = reduction
        self.register_buffer("doc_pos_weight", torch.tensor([6.0], dtype=torch.float32))

    def _doc_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.doc_pos_weight.to(logits.device),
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
        teacher_scores = teacher_scores.to(device)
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
            crit_mask = supervision_mask & (labels == 1)
            noncrit_mask = supervision_mask & (labels == 0)

            doc_bce = self._doc_bce(pred_chunk_logit, doc_target)

            distill_loss = torch.tensor(0.0, device=device)
            if supervision_mask.any():
                distill_loss = F.smooth_l1_loss(
                    pred_deltas[supervision_mask],
                    teacher_deltas[supervision_mask],
                    reduction="mean",
                )

            rank_loss = torch.tensor(0.0, device=device)
            crit_margin_loss = torch.tensor(0.0, device=device)
            noncrit_margin_loss = torch.tensor(0.0, device=device)

            if crit_mask.any() and noncrit_mask.any():
                diffs = pred_deltas[crit_mask].unsqueeze(1) - pred_deltas[noncrit_mask].unsqueeze(0)
                rank_loss = torch.relu(self.m1 - diffs).mean()

            if crit_mask.any():
                crit_margin_loss = torch.relu(self.m2 - pred_deltas[crit_mask]).mean()

            if noncrit_mask.any():
                noncrit_margin_loss = torch.relu(pred_deltas[noncrit_mask] + self.m3).mean()

            clue_free_calibration = torch.tensor(0.0, device=device)
            if doc_target.item() == 0.0 and valid_mask.any():
                clue_free_calibration = torch.relu(torch.abs(pred_deltas[valid_mask]) - self.m3).mean()

            example_loss = (
                self.distill_weight * distill_loss
                + self.alpha * rank_loss
                + self.beta * crit_margin_loss
                + self.gamma * noncrit_margin_loss
                + self.bce_weight * doc_bce
                + self.clue_free_calibration_weight * clue_free_calibration
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = torch.stack(per_example_losses)
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses

