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
        model_outputs: torch.Tensor, # Shape: [Total_Sequences_In_Batch]
        origin_ids: torch.Tensor,    # Shape: [Total_Sequences_In_Batch]
        context_indices: torch.Tensor, # Shape: [Total_Sequences_In_Batch] (0 for full, k+1 for \setminus s_k)
        labels_map: Dict[int, torch.Tensor], # Maps original example_id to its *full* list/tensor of labels
    ) -> torch.Tensor:

        if model_outputs.ndim > 1 and model_outputs.shape[1] == 1:
            model_outputs = model_outputs.squeeze(-1)

        unique_origin_ids = torch.unique(origin_ids).tolist()
        per_example_losses = []
        device = model_outputs.device

        for ex_id in unique_origin_ids:
            # Mask to get outputs and context_indices for the current example
            example_mask = origin_ids == ex_id
            if not example_mask.any():
                continue

            ex_outputs = model_outputs[example_mask]
            ex_ctx_indices = context_indices[example_mask]

            # Get the score for the full context (p0)
            p0_mask = ex_ctx_indices == 0
            if not p0_mask.any():
                # print(f"Warning: No p0 (full context score) found for example {ex_id}. Skipping.")
                continue
            p0_tensor = ex_outputs[p0_mask]
            if p0_tensor.numel() != 1:
                # print(f"Warning: Found {p0_tensor.numel()} p0 values for example {ex_id}. Expected 1. Skipping.")
                continue
            # p0_tensor is now a scalar tensor

            # Get the original labels for all sentences of this example
            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                # print(f"Warning: No labels found in labels_map for example {ex_id}. Skipping.")
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)
            # n_original_sentences = len(original_labels_for_ex) # Not strictly needed for delta calculation anymore

            # --- Calculate deltas ONLY for the sentences whose removal was processed ---
            actual_deltas = []          # List to store computed delta values
            actual_delta_labels = []    # List to store the label of the sentence corresponding to each delta

            # Iterate through scores that are NOT p0 (i.e., scores for context \setminus sentence_k)
            # These have context_indices > 0
            processed_sentence_scores_mask = ex_ctx_indices > 0
            if not processed_sentence_scores_mask.any():
                # This example might have had 0 sentences originally, or 0 selected after sampling.
                # If only p0 is present, no deltas can be computed.
                # Depending on desired behavior, could assign a zero loss or skip.
                # The original code would also skip if `found_all_p_i` was false early.
                # print(f"Info: No sentence removal scores (p_i+1) found for example {ex_id} to compute deltas. Skipping example.")
                continue

            scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
            # Original indices of the sentences that were removed (0-indexed)
            original_indices_of_removed_sents = ex_ctx_indices[processed_sentence_scores_mask] - 1

            for i in range(scores_for_removed_sents.numel()):
                p_k_plus_1_score = scores_for_removed_sents[i] # Score for context \setminus s_k
                original_sent_idx = original_indices_of_removed_sents[i].item() # k (original 0-based index)

                if not (0 <= original_sent_idx < len(original_labels_for_ex)):
                    # print(f"Warning: Invalid original_sent_idx {original_sent_idx} from context_indices for ex {ex_id}. Skipping this delta.")
                    continue
                
                delta = p0_tensor - p_k_plus_1_score # Calculate delta: p0 - p(C \setminus s_k)
                actual_deltas.append(delta)
                actual_delta_labels.append(original_labels_for_ex[original_sent_idx]) # Get label of the k-th original sentence

            if not actual_deltas:
                # print(f"Info: No valid deltas computed for example {ex_id} after iterating scores. Skipping example.")
                continue # No deltas were successfully computed for this example

            # Convert lists of deltas and their labels to tensors
            deltas_tensor = torch.stack(actual_deltas)
            labels_for_deltas_tensor = torch.stack(actual_delta_labels).to(dtype=torch.long) # Ensure labels are long for masking

            # --- The rest of the loss calculation logic remains the same, but uses the filtered deltas ---
            crit_mask = labels_for_deltas_tensor == 1
            noncrit_mask = labels_for_deltas_tensor == 0

            deltas_crit = deltas_tensor[crit_mask]
            deltas_noncrit = deltas_tensor[noncrit_mask]

            num_crit = deltas_crit.shape[0]
            num_noncrit = deltas_noncrit.shape[0]

            l_rank = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad) # Ensure grad tracking
            if num_crit > 0 and num_noncrit > 0:
                # Expand dimensions for broadcasting: deltas_crit (N_crit, 1), deltas_noncrit (N_noncrit)
                diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diffs).sum()

            l_crit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
            if num_crit > 0:
                l_crit = torch.relu(self.m2 - deltas_crit).sum()

            l_noncrit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
            if num_noncrit > 0:
                l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()

            example_loss = (
                self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit
            )
            per_example_losses.append(example_loss)

        if not per_example_losses:
            # print("Warning: No examples could be processed in this batch for loss calculation.")
            return torch.tensor(0.0, device=device, requires_grad=True) # Return a zero loss that requires grad

        final_losses = torch.stack(per_example_losses)

        if self.reduction == "mean":
            return final_losses.mean()
        elif self.reduction == "sum":
            return final_losses.sum()
        else:  # 'none'
            return final_losses


# --- Example Usage (Updated for clarity with new logic) ---
if __name__ == "__main__":
    # Assume we have run a batch through the dataloader (with new collate_fn) and model
    
    # Example 0: N_original=3 sentences, labels=[0, 1, 0] (s1 is critical)
    #   - Assume all 3 are selected for removal (N_original <= MAX_SENTS_FOR_REMOVAL)
    #   - Sequences: p0, p_s0_removed, p_s1_removed, p_s2_removed (4 sequences)
    # Example 1: N_original=2 sentences, labels=[1, 0] (s0 is critical)
    #   - Assume all 2 are selected for removal
    #   - Sequences: p0, p_s0_removed, p_s1_removed (3 sequences)
    # Total sequences in batch = 4 + 3 = 7

    mock_outputs = torch.tensor(
        [
            0.8,  # Ex0_p0 (full context)
            0.75, # Ex0_p_s0_removed (context without original sentence 0)
            0.3,  # Ex0_p_s1_removed (context without original sentence 1)
            0.78, # Ex0_p_s2_removed (context without original sentence 2)
            
            0.6,  # Ex1_p0 (full context)
            0.2,  # Ex1_p_s0_removed (context without original sentence 0)
            0.55, # Ex1_p_s1_removed (context without original sentence 1)
        ]
    ).float().requires_grad_(True)

    mock_origin_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    # context_indices: 0 for p0, (original_idx + 1) for p_s_original_idx_removed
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
        1: torch.tensor([1, 0]),     # Labels for example 1 (original s0, s1)
    }

    loss_criterion = SentenceImportanceLoss(
        m1=0.4, m2=0.15, m3=0.05, alpha=1.0, beta=1.0, gamma=1.0, reduction="mean"
    )

    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )

    print(f"Calculated Loss: {loss_value.item()}") # Expected: 0.16 (same as original if all sentences processed)

    # --- Trace Example 0 (matches original trace if all sentences are processed) ---
    # Ex0: p0=0.8. Original labels: [0, 1, 0]
    # Scores for removed sentences:
    #   - Removing s0 (original_idx 0, label 0): p_s0_removed = 0.75. Delta0 = 0.8 - 0.75 = 0.05
    #   - Removing s1 (original_idx 1, label 1): p_s1_removed = 0.3.  Delta1 = 0.8 - 0.3  = 0.5
    #   - Removing s2 (original_idx 2, label 0): p_s2_removed = 0.78. Delta2 = 0.8 - 0.78 = 0.02
    # actual_deltas = [0.05, 0.5, 0.02]
    # actual_delta_labels = [0, 1, 0]
    # Deltas_crit = [0.5]
    # Deltas_noncrit = [0.05, 0.02]
    # L_rank = 0.0 (relu(0.4 - (0.5-0.05)) + relu(0.4 - (0.5-0.02)))
    # L_crit = 0.0 (relu(0.15 - 0.5))
    # L_noncrit = 0.17 (relu(0.05+0.05) + relu(0.02+0.05))
    # Ex0 Loss = 0.17

    # --- Trace Example 1 (matches original trace if all sentences are processed) ---
    # Ex1: p0=0.6. Original labels: [1, 0]
    # Scores for removed sentences:
    #   - Removing s0 (original_idx 0, label 1): p_s0_removed = 0.2. Delta0 = 0.6 - 0.2 = 0.4
    #   - Removing s1 (original_idx 1, label 0): p_s1_removed = 0.55. Delta1 = 0.6 - 0.55 = 0.05
    # actual_deltas = [0.4, 0.05]
    # actual_delta_labels = [1, 0]
    # Deltas_crit = [0.4]
    # Deltas_noncrit = [0.05]
    # L_rank = 0.05 (relu(0.4 - (0.4-0.05)))
    # L_crit = 0.0 (relu(0.15 - 0.4))
    # L_noncrit = 0.10 (relu(0.05+0.05))
    # Ex1 Loss = 0.15
    # Average Loss = mean(0.17, 0.15) = 0.16
    
    # Test with sampling:
    # Example 2: N_original=3, labels=[0,1,0]. MAX_SENTS_FOR_REMOVAL=1 (for testing sampling)
    # Suppose collate_fn samples only original sentence 1 (critical) for removal.
    # So, for Ex2 (id=2), sequences: p0, p_s1_removed
    mock_outputs_sampled = torch.tensor([
        0.9, # Ex2_p0
        0.2  # Ex2_p_s1_removed (original_idx=1, label=1)
    ]).float().requires_grad_(True)
    mock_origin_ids_sampled = torch.tensor([2, 2])
    mock_context_indices_sampled = torch.tensor([0, 2]) # 0 for p0, 1+1=2 for removing original sentence 1
    mock_labels_map_sampled = {
        2: torch.tensor([0, 1, 0]) # Full original labels
    }
    loss_value_sampled = loss_criterion(
        model_outputs=mock_outputs_sampled,
        origin_ids=mock_origin_ids_sampled,
        context_indices=mock_context_indices_sampled,
        labels_map=mock_labels_map_sampled,
    )
    # Ex2: p0=0.9. Original labels [0,1,0]
    # Processed removal: s1 (original_idx 1, label 1). p_s1_removed = 0.2. Delta1 = 0.9 - 0.2 = 0.7
    # actual_deltas = [0.7], actual_delta_labels = [1]
    # Deltas_crit = [0.7], Deltas_noncrit = []
    # L_rank = 0 (no non-crit deltas)
    # L_crit = relu(0.15 - 0.7) = 0
    # L_noncrit = 0 (no non-crit deltas)
    # Ex2 Loss = 0.0
    print(f"Calculated Loss (Sampled Case): {loss_value_sampled.item()}") # Expected: 0.0
    assert abs(loss_value_sampled.item() - 0.0) < 1e-6, "Sampled case calculation mismatch"

    print(f"Manual Calculation Matches for full processing: {abs(loss_value.item() - 0.16) < 1e-6}")

