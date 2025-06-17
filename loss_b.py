import torch
import torch.nn as nn
from typing import Dict


class SentenceImportanceLoss(nn.Module):
    """Improved capped loss with adaptive margins and baseline regularisation.

    * **Adaptive critical margin** – shrinks with the number of critical sentences
      so that multi‑critical contexts are not over‑penalised.
    * **Baseline term** – forces any context that contains at least one critical
      sentence to reach a minimum score ``baseline_threshold``.
    * **Re‑balanced weights** – ``alpha``, ``beta``, ``gamma`` chosen to prioritise
      ranking while dampening the huge class imbalance in favour of non‑critical
      sentences.
    """

    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.3,
        m3: float = 0.1,
        alpha: float = 1.8,
        beta: float = 1.5,
        gamma: float = 0.8,
        baseline_threshold: float = 0.4,
        lambda_: float = 1.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction type: {reduction}")
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.baseline_threshold = baseline_threshold
        self.lambda_ = lambda_
        self.reduction = reduction

    # ---------------------------------------------------------------------
    # Forward pass
    # ---------------------------------------------------------------------

    def forward(
        self,
        model_outputs: torch.Tensor,  # [B_seq]
        origin_ids: torch.Tensor,     # [B_seq]
        context_indices: torch.Tensor,  # [B_seq] – 0 for full, k+1 for C\s_k
        labels_map: Dict[int, torch.Tensor],  # ex_id -> full labels tensor
    ) -> torch.Tensor:
        """Compute loss for a batch produced by the capped‑sentence sampler."""

        if model_outputs.ndim > 1 and model_outputs.shape[1] == 1:
            model_outputs = model_outputs.squeeze(-1)

        device = model_outputs.device
        per_ex_losses: list[torch.Tensor] = []

        for ex_id in torch.unique(origin_ids).tolist():
            ex_mask = origin_ids == ex_id
            if not ex_mask.any():
                continue

            ex_outputs = model_outputs[ex_mask]
            ex_ctx_idx = context_indices[ex_mask]

            # ------------------------------------------------------------------
            # Full‑context score p0
            # ------------------------------------------------------------------
            p0_mask = ex_ctx_idx == 0
            if not p0_mask.any():
                continue  # no full‑context score – skip
            p0 = ex_outputs[p0_mask]
            if p0.numel() != 1:
                continue  # ambiguous p0 – skip

            full_labels = labels_map.get(ex_id)
            if full_labels is None:
                continue
            full_labels = full_labels.to(device)

            # ------------------------------------------------------------------
            # Scores for sampled removals (context_indices > 0)
            # ------------------------------------------------------------------
            rm_mask = ex_ctx_idx > 0
            if not rm_mask.any():
                continue
            rm_scores = ex_outputs[rm_mask]
            rm_indices = ex_ctx_idx[rm_mask] - 1  # back to original 0‑based idx

            deltas, delta_labels = [], []
            for idx, score in zip(rm_indices, rm_scores):
                idx_int = idx.item()
                if 0 <= idx_int < len(full_labels):
                    deltas.append(p0 - score)
                    delta_labels.append(full_labels[idx_int])
            if not deltas:
                continue

            deltas = torch.stack(deltas)
            delta_labels = torch.stack(delta_labels).long()

            crit_mask = delta_labels == 1
            noncrit_mask = ~crit_mask
            deltas_crit = deltas[crit_mask]
            deltas_non = deltas[noncrit_mask]

            # ------------------------------------------------------------------
            # Adaptive margin for critical sentences
            # ------------------------------------------------------------------
            n_crit = int(crit_mask.sum())
            # m2 / (1 + ln(1+n_crit)) – if n_crit==0 keep original m2
            m2_adapt = self.m2 / (1.0 + torch.log1p(torch.tensor(n_crit, dtype=torch.float, device=device)))

            # ------------------------------------------------------------------
            # Loss components
            # ------------------------------------------------------------------
            l_rank = torch.tensor(0.0, device=device)
            if deltas_crit.numel() and deltas_non.numel():
                diffs = deltas_crit.unsqueeze(1) - deltas_non.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diffs).sum()

            l_crit = torch.relu(m2_adapt - deltas_crit).sum() if deltas_crit.numel() else torch.tensor(0.0, device=device)
            l_non = torch.relu(deltas_non + self.m3).sum() if deltas_non.numel() else torch.tensor(0.0, device=device)

            # baseline term – only when at least one critical sentence exists
            has_clue = full_labels.any()
            l_base = torch.relu(self.baseline_threshold - p0).sum() if has_clue else torch.tensor(0.0, device=device)

            ex_loss = (
                self.alpha * l_rank +
                self.beta * l_crit +
                self.gamma * l_non +
                self.lambda_ * l_base
            )
            per_ex_losses.append(ex_loss)

        if not per_ex_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = torch.stack(per_ex_losses)
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses


# -------------------------------------------------------------------------
# Quick self‑test
# -------------------------------------------------------------------------

if __name__ == "__main__":
    # Two full examples (same toy numbers as original paper)
    mock_out = torch.tensor([
        0.8, 0.75, 0.3, 0.78,  # ex0 – p0, remove s0, s1, s2
        0.6, 0.2, 0.55         # ex1 – p0, remove s0, s1
    ], requires_grad=True)
    mock_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    mock_cidx = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    mock_labels = {0: torch.tensor([0, 1, 0]), 1: torch.tensor([1, 0])}

    crit = SentenceImportanceLoss()
    loss_val = crit(mock_out, mock_ids, mock_cidx, mock_labels)
    print(f"Loss for two‑example batch: {loss_val.item():.3f}")

    # Sanity check – now a single example with one critical removal only
    mock_out2 = torch.tensor([0.9, 0.2], requires_grad=True)  # p0, remove s1
    mock_ids2 = torch.tensor([2, 2])
    mock_cidx2 = torch.tensor([0, 2])
    mock_labels2 = {2: torch.tensor([0, 1, 0])}

    loss_val2 = crit(mock_out2, mock_ids2, mock_cidx2, mock_labels2)
    print(f"Loss for single‑example (sampled) batch: {loss_val2.item():.3f}")

    # Simple assertions: second loss should be 0 because only critical delta
    # but p0 already above baseline.
    assert loss_val2.item() == 0.0, "Expected zero loss for the sampled case"

    print("✅ Self‑test passed.")
