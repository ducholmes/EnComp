"""Original leave-one-out sentence-importance loss.

This is the single loss module for the legacy/original scorer. The amortized
student loss lives separately in `loss_amortized.py`.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SentenceImportanceLoss(nn.Module):
    """Margin + document-BCE loss for explicit leave-one-out scoring.

    For each example, the model scores the full context (`p0`) and selected
    leave-one-out contexts. Sentence deltas are `p0 - p(full \\ sentence_i)`.

    Critical deltas should be large, critical deltas should outrank
    non-critical deltas, non-critical deltas should stay small/negative, and
    the full-context score should classify whether the chunk contains any
    critical sentence.
    """

    def __init__(
        self,
        m1: float = 0.4,
        m2: float = 0.4,
        m3: float = 0.02,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        bce_weight: float = 0.75,
        bce_pos_weight: float = 6.0,
        no_doc_variant_bce: bool = True,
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
        self.bce_weight = bce_weight
        self.no_doc_variant_bce = no_doc_variant_bce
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

    def _empty_loss(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(0.0, device=device, requires_grad=True)

    def _extract_example_scores(
        self,
        model_outputs: torch.Tensor,
        origin_ids: torch.Tensor,
        context_indices: torch.Tensor,
        labels_map: Dict[int, torch.Tensor],
        example_id: int,
    ):
        example_mask = origin_ids == example_id
        if not example_mask.any():
            return None

        ex_outputs = model_outputs[example_mask]
        ex_context_indices = context_indices[example_mask].to(ex_outputs.device)

        p0_mask = ex_context_indices == 0
        if not p0_mask.any():
            return None

        p0 = ex_outputs[p0_mask]
        if p0.numel() != 1:
            return None

        labels = labels_map.get(example_id)
        if labels is None:
            return None
        labels = labels.to(device=ex_outputs.device, dtype=torch.long)

        removed_mask = ex_context_indices > 0
        removed_scores = ex_outputs[removed_mask]
        removed_sentence_indices = ex_context_indices[removed_mask] - 1

        deltas: List[torch.Tensor] = []
        delta_labels: List[torch.Tensor] = []
        for score, sent_idx_tensor in zip(removed_scores, removed_sentence_indices):
            sent_idx = int(sent_idx_tensor.item())
            if 0 <= sent_idx < labels.numel():
                deltas.append(p0.squeeze(0) - score)
                delta_labels.append(labels[sent_idx])

        if deltas:
            delta_tensor = torch.stack(deltas)
            delta_label_tensor = torch.stack(delta_labels).to(dtype=torch.long)
        else:
            delta_tensor = torch.empty(0, device=ex_outputs.device, dtype=ex_outputs.dtype)
            delta_label_tensor = torch.empty(0, device=ex_outputs.device, dtype=torch.long)

        return p0, labels, removed_scores, delta_tensor, delta_label_tensor

    def _answerable_loss(
        self,
        p0: torch.Tensor,
        deltas: torch.Tensor,
        delta_labels: torch.Tensor,
    ) -> torch.Tensor:
        doc_bce = self._doc_bce(p0, torch.ones_like(p0))
        if deltas.numel() == 0:
            return self.bce_weight * doc_bce

        crit_mask = delta_labels == 1
        noncrit_mask = delta_labels == 0
        crit_deltas = deltas[crit_mask]
        noncrit_deltas = deltas[noncrit_mask]

        ranking_loss = torch.tensor(0.0, device=deltas.device)
        if crit_deltas.numel() > 0 and noncrit_deltas.numel() > 0:
            diffs = crit_deltas.unsqueeze(1) - noncrit_deltas.unsqueeze(0)
            ranking_loss = torch.relu(self.m1 - diffs).sum()

        critical_loss = torch.tensor(0.0, device=deltas.device)
        if crit_deltas.numel() > 0:
            critical_loss = torch.relu(self.m2 - crit_deltas).sum()

        noncritical_loss = torch.tensor(0.0, device=deltas.device)
        if noncrit_deltas.numel() > 0:
            noncritical_loss = torch.relu(noncrit_deltas + self.m3).sum()

        margin_loss = (
            self.alpha * ranking_loss
            + self.beta * critical_loss
            + self.gamma * noncritical_loss
        )
        return margin_loss + self.bce_weight * doc_bce

    def _unanswerable_loss(
        self,
        p0: torch.Tensor,
        removed_scores: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        doc_bce = self._doc_bce(p0, torch.zeros_like(p0))
        bce_loss = doc_bce
        if self.no_doc_variant_bce and removed_scores.numel() > 0:
            bce_loss = bce_loss + self._doc_bce(
                removed_scores,
                torch.zeros_like(removed_scores),
            )

        if deltas.numel() == 0:
            return self.bce_weight * bce_loss

        # Keep no-answer sentence removals from changing the score materially.
        delta_similarity_loss = F.smooth_l1_loss(
            deltas,
            torch.zeros_like(deltas),
            reduction="sum",
        )
        return self.bce_weight * bce_loss + self.gamma * delta_similarity_loss

    def forward(
        self,
        model_outputs: torch.Tensor,
        origin_ids: torch.Tensor,
        context_indices: torch.Tensor,
        labels_map: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        if model_outputs.ndim > 1 and model_outputs.shape[-1] == 1:
            model_outputs = model_outputs.squeeze(-1)

        device = model_outputs.device
        per_example_losses = []

        for example_id in torch.unique(origin_ids).tolist():
            extracted = self._extract_example_scores(
                model_outputs=model_outputs,
                origin_ids=origin_ids.to(device),
                context_indices=context_indices,
                labels_map=labels_map,
                example_id=example_id,
            )
            if extracted is None:
                continue

            p0, labels, removed_scores, deltas, delta_labels = extracted
            if (labels == 1).any():
                example_loss = self._answerable_loss(p0, deltas, delta_labels)
            else:
                example_loss = self._unanswerable_loss(p0, removed_scores, deltas)
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return self._empty_loss(device)

        losses = torch.stack(per_example_losses)
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses
