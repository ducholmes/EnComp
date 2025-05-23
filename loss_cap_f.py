import torch
import torch.nn as nn
from typing import Dict


class SentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.2,
        m3: float = 0.05,
        m4: float = 0.1,  # <-- new margin param for no-critical-sentence context
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        delta: float = 0.2,  # <-- new weight param for no-critical-sentence context
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError(f"Invalid reduction type: {reduction}")
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.m4 = m4  # <-- added
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta  # <-- added
        self.reduction = reduction

    def forward(
        self,
        model_outputs: torch.Tensor,
        origin_ids: torch.Tensor,
        context_indices: torch.Tensor,
        labels_map: Dict[int, torch.Tensor],
    ) -> torch.Tensor:

        if model_outputs.ndim > 1 and model_outputs.shape[1] == 1:
            model_outputs = model_outputs.squeeze(-1)

        unique_origin_ids = torch.unique(origin_ids).tolist()
        per_example_losses = []
        device = model_outputs.device

        for ex_id in unique_origin_ids:
            example_mask = origin_ids == ex_id
            if not example_mask.any():
                continue

            ex_outputs = model_outputs[example_mask]
            ex_ctx_indices = context_indices[example_mask]

            p0_tensor = ex_outputs[ex_ctx_indices == 0]
            if p0_tensor.numel() != 1:
                continue
            p0_tensor = p0_tensor.item()

            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)

            processed_sentence_scores_mask = ex_ctx_indices > 0
            if not processed_sentence_scores_mask.any():
                continue

            scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
            original_indices_of_removed_sents = ex_ctx_indices[processed_sentence_scores_mask] - 1

            actual_deltas = []
            actual_delta_labels = []

            for i in range(scores_for_removed_sents.numel()):
                p_k_plus_1_score = scores_for_removed_sents[i]
                original_sent_idx = original_indices_of_removed_sents[i].item()
                if not (0 <= original_sent_idx < len(original_labels_for_ex)):
                    continue
                
                delta = p0_tensor - p_k_plus_1_score
                actual_deltas.append(delta)
                actual_delta_labels.append(original_labels_for_ex[original_sent_idx])

            if not actual_deltas:
                continue

            deltas_tensor = torch.stack(actual_deltas)
            labels_for_deltas_tensor = torch.stack(actual_delta_labels).long()

            crit_mask = labels_for_deltas_tensor == 1
            noncrit_mask = labels_for_deltas_tensor == 0

            deltas_crit = deltas_tensor[crit_mask]
            deltas_noncrit = deltas_tensor[noncrit_mask]

            num_crit = deltas_crit.shape[0]
            num_noncrit = deltas_noncrit.shape[0]

            # --- Minimal modification starts here ---
            if num_crit == 0:
                # No critical sentences scenario
                l_no_crit_reg = torch.relu(deltas_noncrit + self.m4).mean()
                example_loss = self.delta * l_no_crit_reg
            else:
                # Existing logic when critical sentences are present
                l_rank = torch.tensor(0.0, device=device, requires_grad=True)
                if num_noncrit > 0:
                    diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                    l_rank = torch.relu(self.m1 - diffs).mean()

                l_crit = torch.relu(self.m2 - deltas_crit).mean() if num_crit > 0 else torch.tensor(0.0, device=device)
                l_noncrit = torch.relu(deltas_noncrit + self.m3).mean() if num_noncrit > 0 else torch.tensor(0.0, device=device)

                example_loss = (
                    self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit
                )
            # --- Minimal modification ends here ---
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        final_losses = torch.stack(per_example_losses)
        return final_losses.mean() if self.reduction == "mean" else final_losses.sum()
