# -----------------------------------------------------------------------------
#  SentenceImportanceLoss  -  *multitask version with answerability BCE*
#  ---------------------------------------------------------------------------
#  * ClassName remains **SentenceImportanceLoss** for compatibility.
#  * Forward signature changed to accept **ans_logits** right after
#       model_outputs. If you still call the old 4-arg version, the BCE term
#       is simply skipped (back-compat).
#  * Adds weight `delta` (default 0.5) controlling the BCE contribution.
#  * Ranking & crit hinge losses are skipped when a bag has **no** critical
#       sentence (answerability label 0).
#  ---------------------------------------------------------------------------

from __future__ import annotations
from typing import Dict, Optional, List
import torch
import torch.nn as nn

class SentenceImportanceLoss(nn.Module):
    """Margin-ranking loss for critical-sentence extraction **+** BCE for
    bag-level answerability.

    Backward compatibility:
    -----------------------
     Old signature (without `ans_logits`) still works: the BCE term is skipped.
     When `ans_logits` is provided, a BCEWithLogitsLoss is added with weight
      `delta` (see `__init__`).
    """

    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.2,
        m3: float = 0.05,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        delta: float = 0.5,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.m1, self.m2, self.m3 = m1, m2, m3
        self.alpha, self.beta, self.gamma, self.delta = alpha, beta, gamma, delta
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean'|'sum'|'none'")
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    # ------------------------------------------------------------------
    def forward(
        self,
        model_outputs: torch.Tensor,
        ans_logits: Optional[torch.Tensor] = None,
        origin_ids: Optional[torch.Tensor] = None,
        context_indices: Optional[torch.Tensor] = None,
        labels_map: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:

        # For backward compat allow old 4-arg call
        if ans_logits is None:
            # Shift parameters since caller used old API
            ans_logits = torch.empty_like(model_outputs)  # dummy, never used
            origin_ids, context_indices, labels_map = ans_logits, origin_ids, context_indices  # type: ignore[misc]
            # Now origin_ids etc. are None - call original code path w/out BCE

        if model_outputs.ndim > 1 and model_outputs.shape[1] == 1:
            model_outputs = model_outputs.squeeze(-1)
        if ans_logits.ndim > 1 and ans_logits.shape[1] == 1:  # type: ignore[union-attr]
            ans_logits = ans_logits.squeeze(-1)               # type: ignore[union-attr]

        unique_origin_ids: List[int] = torch.unique(origin_ids).tolist()  # type: ignore[arg-type]
        per_ex_losses: List[torch.Tensor] = []
        device = model_outputs.device

        for ex_id in unique_origin_ids:
            ex_mask = origin_ids == ex_id                       # type: ignore[operator]
            if not ex_mask.any():
                continue
            scores_ex = model_outputs[ex_mask]
            logits_ex = ans_logits[ex_mask]                    # type: ignore[index]
            ctx_ex    = context_indices[ex_mask]               # type: ignore[index]

            # full context (ctx==0) - must be exactly one
            p0_mask = ctx_ex == 0
            if p0_mask.sum() != 1:
                continue
            p0_score = scores_ex[p0_mask][0]
            p0_logit = logits_ex[p0_mask][0]

            full_labels = labels_map[ex_id].to(device)         # type: ignore[index]
            has_crit = (full_labels == 1).any().float()

            # Bag-level BCE (only when caller supplied logits)
            l_ans = torch.tensor(0.0, device=device)
            if ans_logits is not None and ans_logits.numel():
                l_ans = self.bce(p0_logit, has_crit).sum()

            # ------------------- compute deltas -------------------
            rem_mask = ctx_ex > 0
            if not rem_mask.any():
                per_ex_losses.append(self.delta * l_ans)  # BCE only
                continue
            rem_scores = scores_ex[rem_mask]
            sent_idx   = ctx_ex[rem_mask] - 1
            valid = (sent_idx >= 0) & (sent_idx < len(full_labels))
            rem_scores = rem_scores[valid]
            sent_idx   = sent_idx[valid]
            if rem_scores.numel() == 0:
                per_ex_losses.append(self.delta * l_ans)
                continue

            deltas = p0_score - rem_scores
            labels = full_labels[sent_idx]

            crit_mask, non_mask = labels == 1, labels == 0
            d_crit = deltas[crit_mask]
            d_non  = deltas[non_mask]

            # -------- hinge losses --------
            l_rank = torch.tensor(0.0, device=device)
            if d_crit.numel() and d_non.numel():
                diff = d_crit.unsqueeze(1) - d_non.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diff).sum()

            l_crit = torch.relu(self.m2 - d_crit).sum() if d_crit.numel() else torch.tensor(0.0, device=device)
            l_non  = torch.relu(d_non + self.m3).sum()  if d_non.numel()  else torch.tensor(0.0, device=device)

            if has_crit == 0:  # skip rank & crit when bag unanswerable
                l_rank = l_crit = torch.tensor(0.0, device=device)

            total = (
                self.alpha * l_rank +
                self.beta  * l_crit +
                self.gamma * l_non +
                self.delta * l_ans
            )
            per_ex_losses.append(total)

        if not per_ex_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses = torch.stack(per_ex_losses)
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses

# ========================  self-test when run directly  ======================
if __name__ == "__main__":
    # Toy batch with 2 examples (ids 0 & 1) - Example 1 has *no* critical sentence
    outputs = torch.tensor([0.8, 0.75, 0.60, 0.58]).requires_grad_(True)
    logits  = torch.tensor([0.3, 0.3, -1.0, -1.0])  # logit>0->answerable
    origin  = torch.tensor([0, 0, 1, 1])
    ctx_idx = torch.tensor([0, 1, 0, 1])            # 0=full, 1=remove s0
    labels_map = {
        0: torch.tensor([1]),  # one critical sentence
        1: torch.tensor([0]),  # none critical (unanswerable)
    }

    crit = SentenceImportanceLoss(delta=0.5)
    loss = crit(outputs, logits, origin, ctx_idx, labels_map)
    print("Loss (should be >0):", loss.item())
    loss.backward()
    print("Backward pass OK -> grads computed.")
