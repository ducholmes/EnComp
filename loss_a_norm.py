import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class FocalBCELoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super(FocalBCELoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: raw logits from your model (before sigmoid)
        targets: binary labels (0 or 1)
        """
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss) # Prevents nans
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss


class SentenceImportanceLoss(nn.Module):
    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.2,
        m3: float = 0.05,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        bce_weight: float = 0.6,
        norm_weight: float = 0.001,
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
        self.bce_weight = bce_weight
        self.norm_weight = norm_weight
        self.reduction = reduction
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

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

        # Compute logit norm regularization term
        logit_norm_loss = self.norm_weight * torch.mean(model_outputs**2)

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
            # p0_tensor is now a scalar tensor

            # Get the original labels for all sentences of this example
            original_labels_for_ex = labels_map.get(ex_id)
            if original_labels_for_ex is None:
                continue
            original_labels_for_ex = original_labels_for_ex.to(device)

            # Check if this is a 'Yes' document (contains any critical sentences)
            has_critical_sentences = (original_labels_for_ex == 1).any().item()

            if has_critical_sentences:
                # 'Yes' document: Apply ranking loss + BCE(p0, 1)
                
                # Calculate ranking loss (same as before)
                actual_deltas = []
                actual_delta_labels = []

                processed_sentence_scores_mask = ex_ctx_indices > 0
                if not processed_sentence_scores_mask.any():
                    # Only p0 present, can't compute ranking loss
                    # But we can still apply BCE loss
                    bce_loss_p0 = self.bce_loss(p0_tensor, torch.ones_like(p0_tensor))
                    example_loss = self.bce_weight * bce_loss_p0
                    per_example_losses.append(example_loss)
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
                    # No valid deltas, only apply BCE
                    bce_loss_p0 = self.bce_loss(p0_tensor, torch.ones_like(p0_tensor))
                    example_loss = self.bce_weight * bce_loss_p0
                    per_example_losses.append(example_loss)
                    continue

                # Compute ranking loss components
                deltas_tensor = torch.stack(actual_deltas)
                labels_for_deltas_tensor = torch.stack(actual_delta_labels).to(dtype=torch.long)

                crit_mask = labels_for_deltas_tensor == 1
                noncrit_mask = labels_for_deltas_tensor == 0

                deltas_crit = deltas_tensor[crit_mask]
                deltas_noncrit = deltas_tensor[noncrit_mask]

                num_crit = deltas_crit.shape[0]
                num_noncrit = deltas_noncrit.shape[0]

                l_rank = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
                if num_crit > 0 and num_noncrit > 0:
                    diffs = deltas_crit.unsqueeze(1) - deltas_noncrit.unsqueeze(0)
                    l_rank = torch.relu(self.m1 - diffs).sum()

                l_crit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
                if num_crit > 0:
                    l_crit = torch.relu(self.m2 - deltas_crit).sum()

                l_noncrit = torch.tensor(0.0, device=device, requires_grad=deltas_tensor.requires_grad)
                if num_noncrit > 0:
                    l_noncrit = torch.relu(deltas_noncrit + self.m3).sum()

                ranking_loss = self.alpha * l_rank + self.beta * l_crit + self.gamma * l_noncrit
                
                # Add BCE loss for p0 (should be high for answerable documents)
                bce_loss_p0 = self.bce_loss(p0_tensor, torch.ones_like(p0_tensor))
                
                example_loss = ranking_loss + self.bce_weight * bce_loss_p0

            else:
                # 'No' document: Only BCE losses, push all scores toward 0
                
                # BCE loss for p0 (should be low for unanswerable documents)
                bce_loss_p0 = self.bce_loss(p0_tensor, torch.zeros_like(p0_tensor))
                
                # BCE losses for all removal variants (should also be low)
                processed_sentence_scores_mask = ex_ctx_indices > 0
                bce_loss_variants = torch.tensor(0.0, device=device, requires_grad=p0_tensor.requires_grad)
                
                if processed_sentence_scores_mask.any():
                    scores_for_removed_sents = ex_outputs[processed_sentence_scores_mask]
                    bce_loss_variants = self.bce_loss(
                        scores_for_removed_sents, 
                        torch.zeros_like(scores_for_removed_sents)
                    ).mean()
                
                example_loss = self.bce_weight * (bce_loss_p0 + bce_loss_variants)

            per_example_losses.append(example_loss)

        if not per_example_losses:
            return logit_norm_loss  # Return just the regularization term if no examples processed

        final_losses = torch.stack(per_example_losses)

        # Add logit norm regularization to the final loss
        if self.reduction == "mean":
            return final_losses.mean() + logit_norm_loss
        elif self.reduction == "sum":
            return final_losses.sum() + logit_norm_loss
        else:  # 'none'
            return final_losses + logit_norm_loss / len(final_losses)  # Distribute regularization evenly


# --- Example Usage ---
if __name__ == "__main__":
    # Test Case 1: 'Yes' document (has critical sentences)
    mock_outputs_yes = torch.tensor([
        0.8,  # p0 (full context)
        0.3,  # p_s1_removed (critical sentence removed)
        0.75  # p_s2_removed (non-critical sentence removed)
    ]).float().requires_grad_(True)
    
    mock_origin_ids_yes = torch.tensor([0, 0, 0])
    mock_context_indices_yes = torch.tensor([0, 2, 3])  # p0, remove s1, remove s2
    mock_labels_map_yes = {0: torch.tensor([0, 1, 0])}  # s1 is critical
    
    # Test Case 2: 'No' document (no critical sentences)
    mock_outputs_no = torch.tensor([
        0.4,  # p0 (full context)
        0.35, # p_s0_removed
        0.38  # p_s1_removed
    ]).float().requires_grad_(True)
    
    mock_origin_ids_no = torch.tensor([1, 1, 1])
    mock_context_indices_no = torch.tensor([0, 1, 2])  # p0, remove s0, remove s1
    mock_labels_map_no = {1: torch.tensor([0, 0])}  # Both non-critical
    
    # Combined batch
    mock_outputs = torch.cat([mock_outputs_yes, mock_outputs_no])
    mock_origin_ids = torch.cat([mock_origin_ids_yes, mock_origin_ids_no])
    mock_context_indices = torch.cat([mock_context_indices_yes, mock_context_indices_no])
    mock_labels_map = {**mock_labels_map_yes, **mock_labels_map_no}
    
    loss_criterion = SentenceImportanceLoss(
        m1=0.4, m2=0.15, m3=0.05, 
        alpha=1.0, beta=1.0, gamma=1.0, 
        bce_weight=1.0, 
        norm_weight=0.001,
        reduction="mean"
    )
    
    loss_value = loss_criterion(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )
    
    print(f"Combined Loss (with regularization): {loss_value.item()}")
    
    # Test without regularization for comparison
    loss_criterion_no_reg = SentenceImportanceLoss(
        m1=0.4, m2=0.15, m3=0.05, 
        alpha=1.0, beta=1.0, gamma=1.0, 
        bce_weight=1.0, 
        norm_weight=0.0,  # No regularization
        reduction="mean"
    )
    
    loss_value_no_reg = loss_criterion_no_reg(
        model_outputs=mock_outputs,
        origin_ids=mock_origin_ids,
        context_indices=mock_context_indices,
        labels_map=mock_labels_map,
    )
    
    print(f"Combined Loss (without regularization): {loss_value_no_reg.item()}")
    
    # Calculate the regularization term separately for verification
    reg_term = 0.001 * torch.mean(mock_outputs**2)
    print(f"Regularization term: {reg_term.item()}")
    print(f"Difference: {abs((loss_value_no_reg + reg_term).item() - loss_value.item())}")
    
    # For inference, you would use: torch.sigmoid(p0) > 0.5 to classify documents
    print("Note: For inference, use torch.sigmoid(p0) > 0.5 to classify answerability")
    
    # Test individual cases
    loss_yes_only = loss_criterion(
        model_outputs=mock_outputs_yes,
        origin_ids=mock_origin_ids_yes,
        context_indices=mock_context_indices_yes,
        labels_map=mock_labels_map_yes,
    )
    
    loss_no_only = loss_criterion(
        model_outputs=mock_outputs_no,
        origin_ids=mock_origin_ids_no,
        context_indices=mock_context_indices_no,
        labels_map=mock_labels_map_no,
    )
    
    print(f"'Yes' document loss (with regularization): {loss_yes_only.item()}")
    print(f"'No' document loss (with regularization): {loss_no_only.item()}")
    
    # Test extreme logits to see regularization effect
    extreme_outputs = torch.tensor([10.0, -8.0, 15.0]).float().requires_grad_(True)
    extreme_origin_ids = torch.tensor([0, 0, 0])
    extreme_context_indices = torch.tensor([0, 1, 2])
    extreme_labels_map = {0: torch.tensor([1, 0])}
    
    extreme_loss = loss_criterion(
        model_outputs=extreme_outputs,
        origin_ids=extreme_origin_ids,
        context_indices=extreme_context_indices,
        labels_map=extreme_labels_map,
    )
    
    extreme_loss_no_reg = loss_criterion_no_reg(
        model_outputs=extreme_outputs,
        origin_ids=extreme_origin_ids,
        context_indices=extreme_context_indices,
        labels_map=extreme_labels_map,
    )
    
    print(f"Extreme logits loss (with regularization): {extreme_loss.item()}")
    print(f"Extreme logits loss (without regularization): {extreme_loss_no_reg.item()}")
    print(f"Regularization penalty for extreme logits: {0.001 * torch.mean(extreme_outputs**2).item()}")
    
    # Verify gradients
    loss_value.backward()
    print("Gradients computed successfully!")