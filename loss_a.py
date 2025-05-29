import torch
import torch.nn as nn
from typing import Dict

class SentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.5,        # margin for ranking loss
        m2: float = 0.3,        # margin for critical sentence loss
        m3: float = 0.1,       # margin for non-critical sentence loss
        m4: float = 0.3,        # threshold for non-answerable context penalty
        alpha: float = 1.0,     # weight for ranking loss
        beta: float = 1.0,      # weight for critical loss
        gamma: float = 1.0,     # weight for non-critical loss
        delta_weight: float = 1.0, # weight for non-answerable penalty
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError(f"Invalid reduction type: {reduction}")
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.m4 = m4
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta_weight = delta_weight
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

            p0_mask = ex_ctx_indices == 0
            if not p0_mask.any():
                # print(f"Warning: No p0 (full context score) found for example {ex_id}. Skipping.")
                continue
            
            p0_tensor = ex_outputs[p0_mask]
            if p0_tensor.numel() != 1:
                # print(f"Warning: Found {p0_tensor.numel()} p0 values for example {ex_id}. Expected 1. Skipping.")
                continue

            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                # print(f"Warning: No labels found in labels_map for example {ex_id}. Skipping.")
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)

            has_critical_sentences_original = (original_labels_for_ex == 1).any().item()

            actual_deltas = []
            actual_delta_labels = []

            processed_sentence_scores_mask = ex_ctx_indices > 0
            if processed_sentence_scores_mask.any():
                scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
                original_indices_of_removed_sents = ex_ctx_indices[processed_sentence_scores_mask] - 1

                for i in range(scores_for_removed_sents.numel()):
                    p_k_plus_1_score = scores_for_removed_sents[i]
                    original_sent_idx = original_indices_of_removed_sents[i].item()

                    if not (0 <= original_sent_idx < len(original_labels_for_ex)):
                        # print(f"Warning: Invalid original_sent_idx {original_sent_idx} for ex {ex_id}. Skipping delta.")
                        continue
                    
                    delta_val = p0_tensor.squeeze() - p_k_plus_1_score.squeeze()
                    actual_deltas.append(delta_val)
                    actual_delta_labels.append(original_labels_for_ex[original_sent_idx])

            l_rank = torch.tensor(0.0, device=device, requires_grad=p0_tensor.requires_grad)
            l_crit = torch.tensor(0.0, device=device, requires_grad=p0_tensor.requires_grad)
            l_noncrit = torch.tensor(0.0, device=device, requires_grad=p0_tensor.requires_grad)
            l_nonanswerable = torch.tensor(0.0, device=device, requires_grad=p0_tensor.requires_grad)

            if actual_deltas:
                deltas_tensor = torch.stack(actual_deltas)
                labels_for_deltas_tensor = torch.stack(actual_delta_labels).to(dtype=torch.long)

                if has_critical_sentences_original:
                    crit_mask_for_deltas = labels_for_deltas_tensor == 1
                    noncrit_mask_for_deltas = labels_for_deltas_tensor == 0

                    deltas_crit = deltas_tensor[crit_mask_for_deltas]
                    deltas_noncrit = deltas_tensor[noncrit_mask_for_deltas]

                    num_crit_deltas = deltas_crit.shape[0]
                    num_noncrit_deltas = deltas_noncrit.shape[0]

                    if num_crit_deltas > 0 and num_noncrit_deltas > 0:
                        diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                        l_rank = torch.relu(self.m1 - diffs).sum()
                    
                    if num_crit_deltas > 0:
                        l_crit = torch.relu(self.m2 - deltas_crit).sum()

                    if num_noncrit_deltas > 0:
                        l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()
                else: 
                    l_nonanswerable = torch.relu(p0_tensor.squeeze() - self.m4)
                    if deltas_tensor.numel() > 0:
                        l_noncrit = torch.relu(deltas_tensor + self.m3).sum()
            else: 
                if not has_critical_sentences_original:
                    l_nonanswerable = torch.relu(p0_tensor.squeeze() - self.m4)

            example_loss = (
                self.alpha * l_rank + 
                self.beta * l_crit + 
                self.gamma * l_noncrit + 
                self.delta_weight * l_nonanswerable
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            # print("Warning: No examples processed in batch.")
            return torch.tensor(0.0, device=device, requires_grad=True)

        final_losses = torch.stack(per_example_losses)

        if self.reduction == "mean":
            return final_losses.mean()
        elif self.reduction == "sum":
            return final_losses.sum()
        else:
            return final_losses

if __name__ == "__main__":
    mock_outputs = torch.tensor(
        [
            0.8, 0.75, 0.3, 0.78,
            0.7, 0.65, 0.68,
            0.6,
            0.9, 0.2,
        ]
    ).float().requires_grad_(True)

    mock_origin_ids = torch.tensor(
        [0,0,0,0, 
         1,1,1, 
         2, 
         3,3]
    )
    mock_context_indices = torch.tensor(
        [
            0, 1, 2, 3,
            0, 1, 2,
            0,
            0, 2, 
        ]
    )

    mock_labels_map = {
        0: torch.tensor([0, 1, 0]),
        1: torch.tensor([0, 0]),
        2: torch.tensor([]),
        3: torch.tensor([0, 1, 0]),
    }

    loss_criterion = SentenceImportanceLoss(
        m1=0.4, m2=0.15, m3=0.05, m4=0.3, 
        alpha=1.0, beta=1.0, gamma=1.0, delta_weight=2.0, 
        reduction="mean"
    )

    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )
    print(f"Calculated Enhanced Loss (Capped): {loss_value.item()}")

    expected_loss_ex0 = 0.17
    expected_loss_ex1 = 0.97 
    expected_loss_ex2 = 0.60
    expected_loss_ex3 = 0.0
    expected_total_mean_loss = (expected_loss_ex0 + expected_loss_ex1 + expected_loss_ex2 + expected_loss_ex3) / 4
    
    print(f"Expected Mean Loss: {expected_total_mean_loss}")
    assert abs(loss_value.item() - expected_total_mean_loss) < 1e-6, "Manual calculation mismatch"
    print("Test passed!")