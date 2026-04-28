from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinarySentenceClassificationLoss(nn.Module):
    """Direct sentence keep/reject BCE baseline.

    The model reuses TextProbNet's amortized sentence head, but its per-sentence
    outputs are interpreted as binary logits instead of leave-one-out deltas.
    """

    def __init__(
        self,
        sentence_pos_weight: float = 1.0,
        doc_bce_weight: float = 0.0,
        count_weight: float = 0.1,
    ):
        super().__init__()
        if sentence_pos_weight <= 0:
            raise ValueError("sentence_pos_weight must be positive.")
        if doc_bce_weight < 0:
            raise ValueError("doc_bce_weight must be non-negative.")
        if count_weight < 0:
            raise ValueError("count_weight must be non-negative.")

        self.doc_bce_weight = doc_bce_weight
        self.count_weight = count_weight
        self.register_buffer(
            "sentence_pos_weight",
            torch.tensor([sentence_pos_weight], dtype=torch.float32),
        )

    def forward(
        self,
        sentence_logits: torch.Tensor,
        sentence_valid_mask: torch.Tensor,
        sentence_labels: torch.Tensor,
        doc_logits: torch.Tensor | None = None,
        doc_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = sentence_logits.device
        labels = sentence_labels.to(device=device)
        valid_mask = sentence_valid_mask.to(device=device) & (labels >= 0)
        if not valid_mask.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        target = labels[valid_mask].to(dtype=sentence_logits.dtype)
        sentence_loss = F.binary_cross_entropy_with_logits(
            sentence_logits[valid_mask],
            target,
            pos_weight=self.sentence_pos_weight.to(device=device, dtype=sentence_logits.dtype),
            reduction="mean",
        )

        total_loss = sentence_loss

        if self.doc_bce_weight > 0 and doc_logits is not None and doc_labels is not None:
            doc_loss = F.binary_cross_entropy_with_logits(
                doc_logits,
                doc_labels.to(device=device, dtype=doc_logits.dtype),
                reduction="mean",
            )
            total_loss = total_loss + self.doc_bce_weight * doc_loss

        if self.count_weight > 0:
            per_example_losses = []
            probabilities = torch.sigmoid(sentence_logits)
            for row_idx in range(sentence_logits.size(0)):
                row_mask = valid_mask[row_idx]
                if not row_mask.any():
                    continue
                predicted_count = probabilities[row_idx][row_mask].sum()
                target_count = labels[row_idx][row_mask].to(dtype=probabilities.dtype).sum()
                denom = row_mask.sum().to(dtype=probabilities.dtype).clamp_min(1.0)
                per_example_losses.append(
                    F.smooth_l1_loss(predicted_count / denom, target_count / denom, reduction="mean")
                )
            if per_example_losses:
                total_loss = total_loss + self.count_weight * torch.stack(per_example_losses).mean()

        return total_loss

