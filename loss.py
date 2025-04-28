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
            mask = origin_ids == ex_id
            if not mask.any():
                continue

            ex_outputs = model_outputs[mask]
            ex_ctx_indices = context_indices[mask]

            p0_mask = ex_ctx_indices == 0
            if not p0_mask.any():
                continue
            # --- Keep p0 as a tensor ---
            p0_tensor = ex_outputs[p0_mask]  # Shape [1]
            # Ensure it's really just one value
            if p0_tensor.numel() != 1:
                print(
                    f"Warning: Found {p0_tensor.numel()} p0 values for example {ex_id}. Skipping."
                )
                continue

            labels = labels_map.get(ex_id)
            if labels is None:
                continue
            labels = labels.to(device)
            n_sentences = len(labels)

            deltas = torch.zeros(n_sentences, device=device)
            found_all_p_i = True
            for i in range(n_sentences):
                p_i_mask = ex_ctx_indices == (i + 1)
                if not p_i_mask.any():
                    found_all_p_i = False
                    break
                # --- Keep p_{i+1} as a tensor ---
                p_i_plus_1_tensor = ex_outputs[p_i_mask]  # Shape [1]
                if p_i_plus_1_tensor.numel() != 1:
                    print(
                        f"Warning: Found {p_i_plus_1_tensor.numel()} p_{i+1} values for example {ex_id}. Skipping."
                    )
                    found_all_p_i = False
                    break
                # --- Calculate delta using tensors ---
                deltas[i] = (
                    p0_tensor - p_i_plus_1_tensor
                )  # Tensor subtraction preserves graph

            if not found_all_p_i:
                continue

            # --- The rest of the calculation remains the same ---
            # It now operates on the 'deltas' tensor which requires grad
            crit_mask = labels == 1
            noncrit_mask = labels == 0

            deltas_crit = deltas[crit_mask]
            deltas_noncrit = deltas[noncrit_mask]

            num_crit = deltas_crit.shape[0]
            num_noncrit = deltas_noncrit.shape[0]

            l_rank = torch.tensor(0.0, device=device)
            if num_crit > 0 and num_noncrit > 0:
                diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diffs).sum()

            l_crit = torch.tensor(0.0, device=device)
            if num_crit > 0:
                l_crit = torch.relu(self.m2 - deltas_crit).sum()

            l_noncrit = torch.tensor(0.0, device=device)
            if num_noncrit > 0:
                l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()

            example_loss = (
                self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            print(
                "Warning: No examples could be processed in this batch for loss calculation."
            )
            return torch.tensor(0.0, device=device, requires_grad=True)

        final_losses = torch.stack(per_example_losses)

        if self.reduction == "mean":
            return final_losses.mean()
        elif self.reduction == "sum":
            return final_losses.sum()
        else:  # 'none'
            return final_losses


# --- Example Usage ---
if __name__ == "__main__":
    # Assume we have run a batch through the dataloader and model
    # Dummy data mimicking batch output structure:
    # Example 0: N=3 sentences, labels=[0, 1, 0] -> Needs 4 passes
    # Example 1: N=2 sentences, labels=[1, 0] -> Needs 3 passes
    # Total sequences B_seq = 4 + 3 = 7

    # Mock Model Outputs (Probabilities)
    # Order: Ex0_p0, Ex0_p1(\s0), Ex0_p2(\s1), Ex0_p3(\s2), Ex1_p0, Ex1_p1(\s0), Ex1_p2(\s1)
    mock_outputs = torch.tensor(
        [
            0.8,
            0.75,
            0.3,
            0.78,  # Example 0 (p0=0.8, p_no=0.75, p_crit=0.3, p_no=0.78)
            0.6,
            0.2,
            0.55,  # Example 1 (p0=0.6, p_crit=0.2, p_no=0.55)
        ]
    ).float()  # Shape [7]

    # Mock Tracking Info from Dataloader
    mock_origin_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1])  # Example IDs
    mock_context_indices = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2]
    )  # 0=full, i+1 = \setminus s_i

    # Mock Labels Map from Dataloader
    mock_labels_map = {
        0: torch.tensor([0, 1, 0]),  # Labels for example 0
        1: torch.tensor([1, 0]),  # Labels for example 1
    }

    # Instantiate the loss function
    loss_criterion = SentenceImportanceLoss(
        m1=0.4, m2=0.15, m3=0.05, alpha=1.0, beta=1.0, gamma=1.0, reduction="mean"
    )

    # Calculate loss
    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )

    print(f"Calculated Loss: {loss_value.item()}")

    # --- Let's trace Example 0 ---
    # p0=0.8, p1=0.75, p2=0.3, p3=0.78
    # labels=[0, 1, 0] -> s1 is critical (index 1)
    # Delta_0 (noncrit) = p0 - p1 = 0.8 - 0.75 = 0.05
    # Delta_1 (critical) = p0 - p2 = 0.8 - 0.3 = 0.5
    # Delta_2 (noncrit) = p0 - p3 = 0.8 - 0.78 = 0.02
    # Deltas_crit = [0.5]
    # Deltas_noncrit = [0.05, 0.02]
    # L_rank:
    #   relu(0.4 - (0.5 - 0.05)) = relu(0.4 - 0.45) = relu(-0.05) = 0.0
    #   relu(0.4 - (0.5 - 0.02)) = relu(0.4 - 0.48) = relu(-0.08) = 0.0
    #   Total L_rank = 0.0
    # L_crit:
    #   relu(0.15 - 0.5) = relu(-0.35) = 0.0
    #   Total L_crit = 0.0
    # L_noncrit:
    #   relu(0.05 + 0.05) = relu(0.10) = 0.10
    #   relu(0.02 + 0.05) = relu(0.07) = 0.07
    #   Total L_noncrit = 0.10 + 0.07 = 0.17
    # Example 0 Loss = 1*0.0 + 1*0.0 + 1*0.17 = 0.17

    # --- Let's trace Example 1 ---
    # p0=0.6, p1=0.2, p2=0.55
    # labels=[1, 0] -> s0 is critical (index 0)
    # Delta_0 (critical) = p0 - p1 = 0.6 - 0.2 = 0.4
    # Delta_1 (noncrit) = p0 - p2 = 0.6 - 0.55 = 0.05
    # Deltas_crit = [0.4]
    # Deltas_noncrit = [0.05]
    # L_rank:
    #   relu(0.4 - (0.4 - 0.05)) = relu(0.4 - 0.35) = relu(0.05) = 0.05
    #   Total L_rank = 0.05
    # L_crit:
    #   relu(0.15 - 0.4) = relu(-0.25) = 0.0
    #   Total L_crit = 0.0
    # L_noncrit:
    #   relu(0.05 + 0.05) = relu(0.10) = 0.10
    #   Total L_noncrit = 0.10
    # Example 1 Loss = 1*0.05 + 1*0.0 + 1*0.10 = 0.15

    # Average Loss = mean(0.17, 0.15) = 0.16
    print(f"Manual Calculation Matches: {abs(loss_value.item() - 0.16) < 1e-6}")
