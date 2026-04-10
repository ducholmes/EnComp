import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from transformers import AutoTokenizer
import torch.nn as nn
from collections import defaultdict
from scipy import stats

from amortized_data import build_amortized_student_batch


class BaseInferenceStrategy:
    """Enhanced base class with common utilities"""
    
    def __init__(self):
        self.statistics = defaultdict(list)  # For tracking performance
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict] = None,
        **kwargs
    ) -> List[str]:
        """Enhanced prediction interface with context information"""
        raise NotImplementedError
    
    def get_delta_statistics(self, deltas: Dict[int, float]) -> Dict[str, float]:
        """Calculate comprehensive delta statistics"""
        if not deltas:
            return {}
        
        values = list(deltas.values())
        positive_values = [v for v in values if v > 0]
        
        stats_dict = {
            'mean': np.mean(values),
            'std': np.std(values),
            'median': np.median(values),
            'q75': np.percentile(values, 75),
            'q90': np.percentile(values, 90),
            'q95': np.percentile(values, 95),
            'max': max(values),
            'min': min(values),
            'positive_ratio': len(positive_values) / len(values) if values else 0,
        }
        
        if positive_values:
            stats_dict.update({
                'positive_mean': np.mean(positive_values),
                'positive_std': np.std(positive_values),
                'positive_median': np.median(positive_values),
            })
        
        return stats_dict


class LossAwareStrategy(BaseInferenceStrategy):
    """Strategy that mirrors the training loss function margins"""
    
    def __init__(self, m1: float = 0.5, m2: float = 0.3, m3: float = 0.1, 
                 adaptive_margins: bool = True, confidence_threshold: float = 0.7):
        super().__init__()
        self.m1 = m1  # Ranking margin
        self.m2 = m2  # Critical threshold
        self.m3 = m3  # Non-critical margin
        self.adaptive_margins = adaptive_margins
        self.confidence_threshold = confidence_threshold
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict] = None,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []
        
        n_sentences = len(deltas)
        predictions = ["no"] * n_sentences
        stats = self.get_delta_statistics(deltas)
        
        # Adaptive margin adjustment based on delta distribution
        effective_m2 = self.m2
        effective_m3 = self.m3
        
        if self.adaptive_margins and stats:
            # Adjust m2 based on positive delta distribution
            if stats.get('positive_std', 0) > 0.1:  # High variance
                effective_m2 = max(self.m2 * 0.8, stats.get('positive_median', self.m2))
            elif stats.get('positive_ratio', 0) < 0.3:  # Few positive deltas
                effective_m2 = self.m2 * 0.7
            
            # Adjust m3 based on negative delta behavior
            negative_deltas = [d for d in deltas.values() if d <= 0]
            if negative_deltas and abs(np.mean(negative_deltas)) > self.m3:
                effective_m3 = abs(np.mean(negative_deltas)) * 0.8
        
        # Primary classification using loss-aware thresholds
        candidates = []
        for i, delta in deltas.items():
            confidence_score = 0.0
            
            # Positive delta requirement (mirrors L_crit in loss)
            if delta >= effective_m2:
                confidence_score += 0.4
            elif delta > min_positive_delta:
                confidence_score += 0.2 * (delta / effective_m2)
            
            # Ranking advantage (mirrors L_rank in loss)
            other_deltas = [d for j, d in deltas.items() if j != i]
            if other_deltas:
                ranking_advantage = sum(1 for d in other_deltas if delta - d >= self.m1)
                ranking_ratio = ranking_advantage / len(other_deltas)
                confidence_score += 0.3 * ranking_ratio
            
            # Relative strength within example
            if stats.get('max', 0) > 0:
                relative_strength = delta / stats['max']
                confidence_score += 0.3 * relative_strength
            
            candidates.append((i, delta, confidence_score))
        
        # Sort by confidence score
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        # Apply confidence threshold with fallback logic
        selected = [(i, delta) for i, delta, conf in candidates if conf >= self.confidence_threshold]
        
        # Fallback: ensure we don't miss obvious positives
        if not selected and candidates:
            # Take top candidate if it has reasonable delta
            top_candidate = candidates[0]
            if top_candidate[1] > max(min_positive_delta, effective_m2 * 0.5):
                selected = [(top_candidate[0], top_candidate[1])]
        
        # Additional quality control: limit selection to reasonable ratio
        max_selections = max(1, int(n_sentences * 0.4))  # At most 40% of sentences
        if len(selected) > max_selections:
            selected = sorted(selected, key=lambda x: x[1], reverse=True)[:max_selections]
        
        for i, _ in selected:
            predictions[i] = "yes"
        
        return predictions


class DynamicThresholdStrategy(BaseInferenceStrategy):
    """Strategy with dynamic threshold based on example characteristics"""
    
    def __init__(self, base_threshold: float = 0.2, sensitivity: float = 1.0):
        super().__init__()
        self.base_threshold = base_threshold
        self.sensitivity = sensitivity
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict] = None,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []
        
        n_sentences = len(deltas)
        predictions = ["no"] * n_sentences
        stats = self.get_delta_statistics(deltas)
        
        # Dynamic threshold calculation
        dynamic_threshold = self.base_threshold
        
        # Adjust based on sentence count (more sentences -> lower threshold)
        if n_sentences > 10:
            dynamic_threshold *= 0.8
        elif n_sentences < 5:
            dynamic_threshold *= 1.2
        
        # Adjust based on delta distribution
        if stats.get('positive_ratio', 0) < 0.2:  # Few positive deltas
            dynamic_threshold *= 0.7
        elif stats.get('positive_ratio', 0) > 0.6:  # Many positive deltas
            dynamic_threshold *= 1.3
        
        # Adjust based on variance
        if stats.get('std', 0) > 0.3:  # High variance
            dynamic_threshold = max(dynamic_threshold, stats.get('median', dynamic_threshold))
        
        # Apply sensitivity factor
        dynamic_threshold *= (2.0 - self.sensitivity)  # sensitivity=1.0 -> no change
        dynamic_threshold = max(dynamic_threshold, min_positive_delta)
        
        # Gap-based refinement
        positive_deltas = sorted([d for d in deltas.values() if d > min_positive_delta], reverse=True)
        if len(positive_deltas) > 1:
            gaps = [positive_deltas[i] - positive_deltas[i+1] for i in range(len(positive_deltas)-1)]
            if gaps:
                max_gap_idx = np.argmax(gaps)
                if gaps[max_gap_idx] > 0.1:  # Significant gap
                    gap_threshold = positive_deltas[max_gap_idx + 1]
                    dynamic_threshold = max(dynamic_threshold, gap_threshold)
        
        # Apply threshold
        for i, delta in deltas.items():
            if delta >= dynamic_threshold:
                predictions[i] = "yes"
        
        return predictions


class HierarchicalStrategy(BaseInferenceStrategy):
    """Two-stage hierarchical strategy: coarse filtering + fine-grained selection"""
    
    def __init__(self, coarse_threshold: float = 0.1, fine_percentile: float = 80.0,
                 max_selection_ratio: float = 0.3):
        super().__init__()
        self.coarse_threshold = coarse_threshold
        self.fine_percentile = fine_percentile
        self.max_selection_ratio = max_selection_ratio
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict] = None,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []
        
        n_sentences = len(deltas)
        predictions = ["no"] * n_sentences
        
        # Stage 1: Coarse filtering
        coarse_candidates = {}
        effective_coarse_threshold = max(self.coarse_threshold, min_positive_delta)
        
        for i, delta in deltas.items():
            if delta >= effective_coarse_threshold:
                coarse_candidates[i] = delta
        
        if not coarse_candidates:
            return predictions
        
        # Stage 2: Fine-grained selection
        candidate_values = list(coarse_candidates.values())
        fine_threshold = np.percentile(candidate_values, self.fine_percentile)
        fine_threshold = max(fine_threshold, effective_coarse_threshold)
        
        # Apply maximum selection ratio
        max_selections = max(1, int(n_sentences * self.max_selection_ratio))
        
        # Select candidates above fine threshold
        fine_candidates = [(i, delta) for i, delta in coarse_candidates.items() 
                          if delta >= fine_threshold]
        
        # Sort by delta value and limit selections
        fine_candidates.sort(key=lambda x: x[1], reverse=True)
        final_selections = fine_candidates[:max_selections]
        
        for i, _ in final_selections:
            predictions[i] = "yes"
        
        return predictions


def run_enhanced_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    strategy: str = "loss_aware",
    min_positive_delta: float = 0.0,
    **strategy_kwargs
) -> List[Dict[str, Any]]:
    """
    Enhanced inference function with improved strategies
    """
    
    # Initialize strategy
    strategy_map = {
        "loss_aware": LossAwareStrategy,
        "dynamic": DynamicThresholdStrategy,
        "hierarchical": HierarchicalStrategy,
    }
    
    if strategy not in strategy_map:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {list(strategy_map.keys())}")
    
    inference_strategy = strategy_map[strategy](**strategy_kwargs)
    model.eval()
    model.to(device)

    if getattr(model, "model_variant", "legacy") == "amortized":
        batch_examples = []
        for example_index, data_example in enumerate(data_examples):
            sentences_data = data_example.get("sentences", [])
            batch_examples.append(
                {
                    "example_id": example_index,
                    "question": data_example["question"],
                    "full_context": data_example["full_context"],
                    "sentence_texts": [s_data["sentence"] for s_data in sentences_data],
                    "sentence_count": len(sentences_data),
                    "labels": [
                        1 if "yes" in s_data.get("label", "").lower() else 0
                        for s_data in sentences_data
                    ],
                }
            )

        student_batch = build_amortized_student_batch(
            batch_of_examples=batch_examples,
            tokenizer=tokenizer,
            max_length=max_length,
        )

        with torch.inference_mode():
            use_bfloat16 = device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                outputs = model(
                    input_ids=student_batch["input_ids"].to(device),
                    attention_mask=student_batch["attention_mask"].to(device),
                    sentence_token_mask=student_batch["sentence_token_mask"].to(device),
                )

        chunk_logits = outputs["chunk_logits"].detach().cpu()
        sentence_deltas = outputs["sentence_deltas"].detach().cpu()
        sentence_valid_mask = outputs["sentence_valid_mask"].detach().cpu()

        processed_examples = []
        for example_index, data_example in enumerate(data_examples):
            out_example = data_example.copy()
            sentences_data = out_example.get("sentences", [])
            n_sentences = len(sentences_data)

            if n_sentences == 0:
                out_example["sentences"] = []
                processed_examples.append(out_example)
                continue

            context_info = {
                "n_sentences": n_sentences,
                "example_index": example_index,
                "question_length": len(data_example["question"].split()),
                "context_length": len(data_example["full_context"].split()),
                "chunk_logit": float(chunk_logits[example_index].item()),
            }

            valid_sentence_indices = [
                sent_idx
                for sent_idx in range(n_sentences)
                if sentence_valid_mask[example_index, sent_idx].item()
            ]
            predicted_labels = ["no"] * n_sentences
            if valid_sentence_indices:
                dense_deltas = {
                    dense_idx: float(sentence_deltas[example_index, original_idx].item())
                    for dense_idx, original_idx in enumerate(valid_sentence_indices)
                }
                dense_predictions = inference_strategy.predict_critical_sentences(
                    dense_deltas,
                    min_positive_delta=min_positive_delta,
                    context_info=context_info,
                    **strategy_kwargs,
                )
                for dense_idx, original_idx in enumerate(valid_sentence_indices):
                    if dense_idx < len(dense_predictions):
                        predicted_labels[original_idx] = dense_predictions[dense_idx]

            updated_sentences = []
            for sent_idx, sentence_original in enumerate(sentences_data):
                sentence_copy = sentence_original.copy()
                sentence_copy["predicted"] = predicted_labels[sent_idx] if sent_idx < len(predicted_labels) else "no"
                updated_sentences.append(sentence_copy)
            out_example["sentences"] = updated_sentences
            processed_examples.append(out_example)

        return processed_examples

    all_texts_to_tokenize: List[Tuple[str, str]] = []
    batch_map: List[Tuple[int, int]] = []
    example_sentence_counts: List[int] = []

    # Prepare inputs (same as original)
    for example_index, data_example in enumerate(data_examples):
        question = data_example["question"]
        full_context_txt = data_example["full_context"]
        sentences_data = data_example.get("sentences", [])
        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        n_sentences = len(sentence_texts)
        example_sentence_counts.append(n_sentences)

        if n_sentences == 0:
            all_texts_to_tokenize.append((question, full_context_txt))
            batch_map.append((example_index, 0))
            continue

        # Input 0: (query, full_context)
        all_texts_to_tokenize.append((question, full_context_txt))
        batch_map.append((example_index, 0))

        # Inputs 1 to N: (query, full_context \setminus sentence_i)
        for i in range(n_sentences):
            sentence_to_remove = sentence_texts[i]
            temp_full_context = full_context_txt

            start_index = temp_full_context.find(sentence_to_remove)
            if start_index != -1:
                ctx_minus_i = temp_full_context[:start_index] + temp_full_context[start_index + len(sentence_to_remove):]
                ctx_minus_i = ctx_minus_i.strip()
            else:
                ctx_minus_i = " ".join([s for idx, s in enumerate(sentence_texts) if idx != i]).strip()

            all_texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt))
            batch_map.append((example_index, i + 1))

    # Run batched forward pass (same as original)
    output_scores: Dict[Tuple[int, int], float] = {}

    if all_texts_to_tokenize:
        tokenized_inputs = tokenizer(
            all_texts_to_tokenize,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        micro_bs = 48  # Use a fixed batch size, no GemmaTextProbNet check

        input_ids_all = tokenized_inputs["input_ids"]
        attention_all = tokenized_inputs["attention_mask"]
        batched_scores_lst = []

        use_bfloat16 = device.type == "cuda"
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            for j in range(0, input_ids_all.size(0), micro_bs):
                ids = input_ids_all[j : j+micro_bs].to(device)
                mask = attention_all[j : j+micro_bs].to(device)
                scores = model(input_ids=ids, attention_mask=mask)[0]
                batched_scores_lst.append(scores.cpu())
        batched_scores = torch.cat(batched_scores_lst, dim=0)

        for i, score in enumerate(batched_scores.tolist()):
            example_index, context_type = batch_map[i]
            output_scores[(example_index, context_type)] = score

    # Process each example with enhanced strategy
    processed_examples = []

    for example_index, data_example in enumerate(data_examples):
        out_example = data_example.copy()
        sentences_data = out_example.get("sentences", [])
        n_sentences = len(sentences_data)

        if n_sentences == 0:
            out_example["sentences"] = []
            processed_examples.append(out_example)
            continue

        s0 = output_scores.get((example_index, 0))
        deltas = {}
        
        for i in range(n_sentences):
            s_i_plus_1 = output_scores.get((example_index, i + 1))
            if s0 is None or s_i_plus_1 is None:
                print(f"Warning: Could not get scores for example index {example_index}")
                for s_data in sentences_data:
                    s_data["predicted"] = "no"
                deltas = {}
                break
            deltas[i] = s0 - s_i_plus_1

        # Create context info for enhanced strategies
        context_info = {
            'n_sentences': n_sentences,
            'example_index': example_index,
            'question_length': len(data_example["question"].split()),
            'context_length': len(data_example["full_context"].split()),
        }

        # Apply enhanced strategy
        if deltas:
            predicted_labels = inference_strategy.predict_critical_sentences(
                deltas, min_positive_delta, context_info, **strategy_kwargs
            )
        else:
            predicted_labels = ["no"] * n_sentences

        # Format output
        updated_sentences = []
        for i, s_data_original in enumerate(sentences_data):
            s_data = s_data_original.copy()
            s_data["predicted"] = predicted_labels[i] if i < len(predicted_labels) else "no"
            updated_sentences.append(s_data)
        out_example["sentences"] = updated_sentences

        processed_examples.append(out_example)

    return processed_examples


# Convenience functions for the new strategies
def run_loss_aware_inference(data_examples, model, tokenizer, device, max_length, **kwargs):
    """Run inference with loss-aware strategy"""
    return run_enhanced_inference(
        data_examples, model, tokenizer, device, max_length,
        strategy="loss_aware", **kwargs
    )
