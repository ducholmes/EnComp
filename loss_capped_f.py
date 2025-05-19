import torch
import torch.nn as nn
from typing import Dict


class SentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.2,
        m3: float = 0.05,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        reduction: str = "mean",
        p0_reg_weight: float = 0.1,  # Weight for p0 regularization
        p0_reg_target: float = 0.0,  # Target value for p0 (0.0 for no clue)
    ):
        super().__init__()
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError(f"Invalid reduction type: {reduction}")
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.reduction = reduction
        self.p0_reg_weight = p0_reg_weight
        self.p0_reg_target = p0_reg_target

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
                continue
            p0_tensor = ex_outputs[p0_mask]
            if p0_tensor.numel() != 1:
                continue
            p0_value = p0_tensor.squeeze()

            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)

            actual_deltas = []
            actual_delta_labels = []

            processed_sentence_scores_mask = ex_ctx_indices > 0
            if not processed_sentence_scores_mask.any():
                continue

            scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
            original_indices_of_removed_sents = ex_ctx_indices[
                processed_sentence_scores_mask
            ] - 1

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
            labels_for_deltas_tensor = torch.stack(actual_delta_labels).to(
                dtype=torch.long
            )

            crit_mask = labels_for_deltas_tensor == 1
            noncrit_mask = labels_for_deltas_tensor == 0

            deltas_crit = deltas_tensor[crit_mask]
            deltas_noncrit = deltas_tensor[noncrit_mask]

            num_crit = deltas_crit.shape[0]
            num_noncrit = deltas_noncrit.shape[0]

            l_rank = torch.tensor(
                0.0, device=device, requires_grad=deltas_tensor.requires_grad
            )
            if num_crit > 0 and num_noncrit > 0:
                diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diffs).sum()

            l_crit = torch.tensor(
                0.0, device=device, requires_grad=deltas_tensor.requires_grad
            )
            if num_crit > 0:
                l_crit = torch.relu(self.m2 - deltas_crit).sum()

            l_noncrit = torch.tensor(
                0.0, device=device, requires_grad=deltas_tensor.requires_grad
            )
            if num_noncrit > 0:
                l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()

            # --- p0 Regularization ---
            p0_reg_loss = self.p0_reg_weight * (p0_value - self.p0_reg_target) ** 2

            example_loss = (
                self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit + p0_reg_loss
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            return torch.tensor(0.0, device=device, requires_grad=True)

        final_losses = torch.stack(per_example_losses)

        if self.reduction == "mean":
            return final_losses.mean()
        elif self.reduction == "sum":
            return final_losses.sum()
        else:  # 'none'
            return final_losses


if __name__ == "__main__":
    mock_outputs = torch.tensor(
        [
            0.8,  # Ex0_p0 (full context)
            0.75,  # Ex0_p_s0_removed (context without original sentence 0)
            0.3,  # Ex0_p_s1_removed (context without original sentence 1)
            0.78,  # Ex0_p_s2_removed (context without original sentence 2)
            0.6,  # Ex1_p0 (full context)
            0.2,  # Ex1_p_s0_removed (context without original sentence 0)
            0.55,  # Ex1_p_s1_removed (context without original sentence 1)
        ]
    ).float().requires_grad_(True)

    mock_origin_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    mock_context_indices = torch.tensor(
        [
            0,  # Ex0_p0
            1,  # Ex0_p_s0_removed (original_idx = 0)
            2,  # Ex0_p_s1_removed (original_idx = 1)
            3,  # Ex0_p_s2_removed (original_idx = 2)
            0,  # Ex1_p0
            1,  # Ex1_p_s0_removed (original_idx = 0)
            2,  # Ex1_p_s1_removed (original_idx = 1)
        ]
    )

    mock_labels_map = {
        0: torch.tensor([0, 1, 0]),  # Labels for example 0 (original s0, s1, s2)
        1: torch.tensor([1, 0]),  # Labels for example 1 (original s0, s1)
    }

    loss_criterion = SentenceImportanceLoss(
        m1=0.4,
        m2=0.15,
        m3=0.05,
        alpha=1.0,
        beta=1.0,
        gamma=1.0,
        reduction="mean",
        p0_reg_weight=0.1,  # Example weight
        p0_reg_target=0.0,  # Example target (0.0 for no clue)
    )

    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )

    print(f"Calculated Loss: {loss_value.item()}")  # Expected: 0.21 (updated)
    assert torch.isclose(
        loss_value, torch.tensor(0.21)
    ), f"Expected 0.21, got {loss_value.item()}"

    # ... (Trace comments can be updated or kept for reference)

    mock_outputs_sampled = torch.tensor(
        [0.9, 0.2]  # Ex2_p0, Ex2_p_s1_removed
    ).float().requires_grad_(True)
    mock_origin_ids_sampled = torch.tensor([2, 2])
    mock_context_indices_sampled = torch.tensor([0, 2])
    mock_labels_map_sampled = {2: torch.tensor([0, 1, 0])}
    loss_value_sampled = loss_criterion(
        model_outputs=mock_outputs_sampled,
        origin_ids=mock_origin_ids_sampled,
        context_indices=mock_context_indices_sampled,
        labels_map=mock_labels_map_sampled,
    )
    print(
        f"Calculated Loss (Sampled Case): {loss_value_sampled.item()}"
    )  # Expected: 0.081 (updated)
    assert torch.isclose(
        loss_value_sampled, torch.tensor(0.081)
    ), f"Expected 0.081, got {loss_value_sampled.item()}"

    print(
        f"Manual Calculation Matches for full processing: {torch.isclose(loss_value, torch.tensor(0.21))}"
    )