import torch
import torch.nn as nn
from typing import Dict


class SentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.4,
        m2: float = 0.35,
        m3: float = 0.03,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        w_bce: float = 0.6,
        bce_pos_weight: float = 5.0,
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
        self.w_bce = w_bce
        self.reduction = reduction
        
        # BCE loss for full context scores
        self.bce_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(bce_pos_weight), 
            reduction='none'
        )
        
        # Dynamic m2 parameters
        self.m2_floor = 3 * m3  # Floor value: 3 times m3
        self.critical_count_for_floor = 6  # Number of critical sentences to reach floor

    def _compute_dynamic_m2(self, num_critical: int) -> float:
        """
        Compute dynamic m2 based on number of critical sentences.
        - If num_critical == 1: return base m2
        - Linear decay from m2 to floor as num_critical increases from 1 to 6
        - If num_critical >= 6: return floor value
        """
        if num_critical <= 1:
            return self.m2
        elif num_critical >= self.critical_count_for_floor:
            return self.m2_floor
        else:
            # Linear interpolation between m2 and floor
            # num_critical ranges from 2 to 5 (since 1 and 6+ are handled above)
            decay_steps = self.critical_count_for_floor - 1  # 5 steps (from 1 to 6)
            current_step = num_critical - 1  # 1 to 5
            decay_rate = (self.m2 - self.m2_floor) / decay_steps
            return self.m2 - (current_step * decay_rate)

    def forward(
        self,
        model_outputs: torch.Tensor,  # Shape: [Total_Sequences_In_Batch]
        origin_ids: torch.Tensor,     # Shape: [Total_Sequences_In_Batch]
        context_indices: torch.Tensor, # Shape: [Total_Sequences_In_Batch] (0 for full, k+1 for \setminus s_k)
        labels_map: Dict[int, torch.Tensor], # Maps original example_id to its *full* list/tensor of labels
    ) -> torch.Tensor:

        if model_outputs.ndim > 1 and model_outputs.shape[1] == 1:
            model_outputs = model_outputs.squeeze(-1)

        unique_origin_ids = torch.unique(origin_ids).tolist()
        per_example_losses = []
        bce_losses = []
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
                continue
            p0_tensor = ex_outputs[p0_mask]
            if p0_tensor.numel() != 1:
                continue

            # Get the original labels for all sentences of this example
            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)

            # --- BCE Loss for p0 (full context) ---
            # Target: 1 if any critical sentences exist, 0 otherwise
            has_critical = (original_labels_for_ex == 1).any().float()
            bce_loss_for_ex = self.bce_loss(p0_tensor, has_critical.unsqueeze(0))
            bce_losses.append(bce_loss_for_ex)

            # --- Calculate deltas ONLY for the sentences whose removal was processed ---
            actual_deltas = []
            actual_delta_labels = []

            # Iterate through scores that are NOT p0
            processed_sentence_scores_mask = ex_ctx_indices > 0
            if not processed_sentence_scores_mask.any():
                # Only p0 present, no deltas can be computed
                # Still add BCE loss for this example
                continue

            scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
            original_indices_of_removed_sents = ex_ctx_indices[processed_sentence_scores_mask] - 1

            for i in range(scores_for_removed_sents.numel()):
                p_k_plus_1_score = scores_for_removed_sents[i]
                original_sent_idx = original_indices_of_removed_sents[i].item()

                if not (0 <= original_sent_idx < len(original_labels_for_ex)):
                    continue
                
                delta = p0_tensor - p_k_plus_1_score
                actual_deltas.append(delta)
                actual_delta_labels.append(original_labels_for_ex[original_sent_idx])

            if not actual_deltas:
                # No deltas computed, but we still have BCE loss
                continue

            # Convert lists to tensors
            deltas_tensor = torch.stack(actual_deltas)
            labels_for_deltas_tensor = torch.stack(actual_delta_labels).to(dtype=torch.long)

            # --- Loss calculation with dynamic m2 ---
            crit_mask = labels_for_deltas_tensor == 1
            noncrit_mask = labels_for_deltas_tensor == 0

            deltas_crit = deltas_tensor[crit_mask]
            deltas_noncrit = deltas_tensor[noncrit_mask]

            num_crit = deltas_crit.shape[0]
            num_noncrit = deltas_noncrit.shape[0]

            # Ranking loss (L_rank)
            l_rank = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
            if num_crit > 0 and num_noncrit > 0:
                diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                l_rank = torch.relu(self.m1 - diffs).sum()

            # Critical loss (L_crit) with dynamic m2
            l_crit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
            if num_crit > 0:
                # Count total critical sentences in the original example (not just processed ones)
                total_critical_count = (original_labels_for_ex == 1).sum().item()
                dynamic_m2 = self._compute_dynamic_m2(total_critical_count)
                l_crit = torch.relu(dynamic_m2 - deltas_crit).sum()

            # Non-critical loss (L_noncrit)
            l_noncrit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
            if num_noncrit > 0:
                l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()

            # Combine ranking, critical, and non-critical losses
            example_loss = (
                self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit
            )
            per_example_losses.append(example_loss)

        # Combine all losses
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        # Add ranking/critical/non-critical losses
        if per_example_losses:
            ranking_losses = torch.stack(per_example_losses)
            if self.reduction == "mean":
                total_loss = total_loss + ranking_losses.mean()
            elif self.reduction == "sum":
                total_loss = total_loss + ranking_losses.sum()
            else:  # 'none' - return separate components
                pass  # Handle separately below

        # Add BCE losses
        if bce_losses:
            bce_loss_tensor = torch.stack(bce_losses)
            if self.reduction == "mean":
                total_loss = total_loss + self.w_bce * bce_loss_tensor.mean()
            elif self.reduction == "sum":
                total_loss = total_loss + self.w_bce * bce_loss_tensor.sum()
            else:  # 'none'
                pass  # Handle separately below

        if self.reduction == "none":
            # Return separate components for advanced usage
            return {
                "ranking_losses": torch.stack(per_example_losses) if per_example_losses else torch.tensor([], device=device),
                "bce_losses": torch.stack(bce_losses) if bce_losses else torch.tensor([], device=device),
                "total_loss": total_loss
            }
        
        return total_loss


# --- Enhanced Example Usage ---
if __name__ == "__main__":
    # Test the enhanced loss function
    
    # Example 0: 3 sentences, 1 critical (labels=[0,1,0])
    # Example 1: 2 sentences, 0 critical (labels=[0,0]) 
    # Example 2: 4 sentences, 3 critical (labels=[1,1,1,0])
    
    mock_outputs = torch.tensor([
        # Example 0: has 1 critical sentence
        0.8,  # p0 (full context)
        0.75, # p_s0_removed (removing non-critical)
        0.3,  # p_s1_removed (removing critical)
        0.78, # p_s2_removed (removing non-critical)
        
        # Example 1: has 0 critical sentences
        0.4,  # p0 (full context)
        0.42, # p_s0_removed (removing non-critical)
        0.41, # p_s1_removed (removing non-critical)
        
        # Example 2: has 3 critical sentences
        0.9,  # p0 (full context)
        0.5,  # p_s0_removed (removing critical)
        0.6,  # p_s1_removed (removing critical)
        0.55, # p_s2_removed (removing critical)
        0.85, # p_s3_removed (removing non-critical)
    ]).float().requires_grad_(True)

    mock_origin_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    mock_context_indices = torch.tensor([
        0, 1, 2, 3,  # Example 0
        0, 1, 2,     # Example 1
        0, 1, 2, 3, 4 # Example 2
    ])

    mock_labels_map = {
        0: torch.tensor([0, 1, 0]),     # 1 critical sentence
        1: torch.tensor([0, 0]),        # 0 critical sentences
        2: torch.tensor([1, 1, 1, 0]),  # 3 critical sentences
    }

    loss_criterion = SentenceImportanceLoss(
        m1=0.4, m2=0.2, m3=0.05, 
        alpha=1.0, beta=1.0, gamma=1.0, 
        w_bce=0.6, bce_pos_weight=5.0,
        reduction="mean"
    )

    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )

    print(f"Enhanced Loss Value: {loss_value.item():.4f}")
    
    # Test dynamic m2 computation
    print(f"\nDynamic m2 values:")
    for num_crit in [1, 2, 3, 4, 5, 6, 7]:
        dynamic_m2 = loss_criterion._compute_dynamic_m2(num_crit)
        print(f"  {num_crit} critical sentences -> m2 = {dynamic_m2:.4f}")
    
    # Test with reduction="none" to see components
    detailed_loss = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )
    
    print(f"\nLoss breakdown:")
    print(f"  Total loss: {detailed_loss.item():.4f}")
    print("  (Includes ranking/critical/non-critical losses + BCE loss)")