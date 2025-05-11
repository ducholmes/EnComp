import torch
import torch.nn as nn
from transformers import AutoTokenizer
import json
from typing import Dict, Any

import numpy as np  # For percentile calculation
import os
import argparse

from model3 import TextProbNet  # Changed from model2 to model3


def run_inference(
    data_example: Dict[str, Any],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
) -> Dict[str, Any]:
    """
    Runs inference on a single data example using TextProbNet (from model3.py),
    and predicts critical sentences based on a percentile threshold of scores.

    Args:
        data_example (Dict[str, Any]): Input dictionary ('question', 'full_context', 'sentences').
        model (nn.Module): The trained model instance (TextProbNet from model3.py).
        tokenizer (AutoTokenizer): The tokenizer instance.
        device (torch.device): The device to run inference on (cpu or cuda).
        max_length (int): Maximum sequence length for the tokenizer.
        delta_percentile_threshold (float): The percentile (0-100) of positive delta scores
                                            to use as a threshold.
        min_positive_delta (float): Minimum positive delta required to be considered critical.

    Returns:
        Dict[str, Any]: A copy of the input dictionary with an added 'predicted'
                        field ('yes'/'no') in each sentence entry.
    """
    model.eval()
    model.to(device) # Ensure model is on the correct device

    question = data_example["question"]
    full_context_txt = data_example["full_context"]
    sentences_data = data_example["sentences"]
    sentence_texts = [s_data["sentence"] for s_data in sentences_data]
    n_sentences = len(sentence_texts)

    if n_sentences == 0:
        out_example = data_example.copy()
        out_example["sentences"] = []
        return out_example

    # --- Step 1: Prepare N+1 inputs ---
    texts_to_tokenize = []
    context_map = {}

    # Input 0: (query, full_context)
    texts_to_tokenize.append((question, full_context_txt))
    context_map[0] = 0

    # Inputs 1 to N: (query, full_context \setminus sentence_i)
    for i in range(n_sentences):
        sentence_to_remove = sentence_texts[i]
        # Ensure replacement is robust, especially if sentence appears multiple times.
        # For this example, a simple replace is used as in the original.
        # Consider more robust removal if sentences are not unique or are substrings of others.
        temp_full_context = full_context_txt
        # Create context by removing only the first occurrence to handle identical sentences
        # if they were to be treated distinctly. However, this method is typically
        # robust if sentences are distinct units.
        start_index = temp_full_context.find(sentence_to_remove)
        if start_index != -1:
             ctx_minus_i = temp_full_context[:start_index] + temp_full_context[start_index + len(sentence_to_remove):]
             ctx_minus_i = ctx_minus_i.strip()
        else:
            # Fallback if sentence not found (should not happen with correct data)
            ctx_minus_i = " ".join([s for idx, s in enumerate(sentence_texts) if idx != i]).strip()

        texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt)) # Use full_context_txt if ctx_minus_i is empty
        context_map[len(texts_to_tokenize) - 1] = i + 1


    tokenized_inputs = tokenizer(
        texts_to_tokenize,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # --- Step 1 (cont.): Run N+1 forward passes ---
    # 'probabilities' will now store the GELU-activated scores from the model
    output_scores = {} # Renamed from 'probabilities' for clarity
    with torch.no_grad():
        for i in range(tokenized_inputs["input_ids"].shape[0]):
            input_ids = tokenized_inputs["input_ids"][i : i + 1].to(device)
            attention_mask = tokenized_inputs["attention_mask"][i : i + 1].to(device)
            
            # The model from model3.py returns (scores, avg_attention_weights)
            # We are interested in the scores (output[0])
            output_tuple = model(input_ids=input_ids, attention_mask=attention_mask)
            current_score = output_tuple[0] # This is the GELU-activated score

            context_type = context_map[i]
            output_scores[context_type] = current_score.item()

    # --- Step 2: Calculate Delta_i scores ---
    s0 = output_scores.get(0) # s0 is the score with the full context
    if s0 is None:
        print(
            f"Warning: Could not get s0 (base score) for {data_example.get('question')}. Assigning 'no' to all."
        )
        out_example = data_example.copy()
        for s_data in out_example["sentences"]:
            s_data["predicted"] = "no"
        return out_example

    deltas = {}
    for i in range(n_sentences):
        s_i_plus_1 = output_scores.get(i + 1) # Score with sentence i removed
        if s_i_plus_1 is None:
            print(
                f"Warning: Missing s_{i+1} for {data_example.get('question')}. Assigning 'no' to all."
            )
            out_example = data_example.copy()
            for s_data in out_example["sentences"]:
                s_data["predicted"] = "no"
            return out_example
        deltas[i] = s0 - s_i_plus_1 # Delta measures the drop in score when sentence i is removed

    # --- Step 3 & 4: Decision Logic (Percentile Threshold) ---
    predicted_labels = ["no"] * n_sentences
    if deltas:
        delta_values = list(deltas.values())
        # Filter for positive deltas: cases where removing the sentence REDUCED the score
        # (or an equivalent interpretation depending on how scores are scaled)
        positive_deltas = [d for d in delta_values if d > min_positive_delta]

        threshold_value = min_positive_delta # Default threshold
        if positive_deltas:
            # Calculate threshold based on the percentile of POSITIVE deltas
            # (100 - delta_percentile_threshold) gives the top X percentile
            # e.g., if delta_percentile_threshold = 90, this is np.percentile(positive_deltas, 10)
            # This means we are looking for deltas in the top (100 - delta_percentile_threshold)%
            # So if delta_percentile_threshold = 90, we take the 10th percentile of positive deltas as threshold,
            # meaning anything above this (top 90% of positive deltas) is critical.
            # Let's adjust to be more intuitive: if delta_percentile_threshold = 90, we want the 90th percentile.
            # The original code used `100.0 - delta_percentile_threshold` which means if threshold is 90, it takes 10th percentile.
            # Let's assume delta_percentile_threshold is "keep deltas above this percentile"
            # If delta_percentile_threshold = 75, means "keep top 25%", so threshold is at 75th percentile.
            
            # Correcting percentile logic: if delta_percentile_threshold is 90, it means we are interested
            # in scores that fall into the top (100-90)=10% of positive delta scores.
            # Thus, the threshold should be the value at the 90th percentile of positive_deltas.
            # A sentence is critical if its delta is >= this threshold.
            # The original `np.percentile(positive_deltas, 100.0 - delta_percentile_threshold)` means:
            # if delta_percentile_threshold = 90, then it's percentile(positive_deltas, 10). This threshold
            # would mark the largest 90% of positive_deltas as critical. This is likely what was intended:
            # a high delta_percentile_threshold (e.g., 90) leads to a lower threshold value, selecting more sentences.
            # If the intention is that delta_percentile_threshold=90 means "top 10% are critical", then it should be
            # np.percentile(positive_deltas, delta_percentile_threshold).
            # Given the original variable name, let's assume `delta_percentile_threshold` means "the percentile value to cut off AT".
            # So, if `delta_percentile_threshold = 90.0`, the threshold value is the 90th percentile of positive deltas.
            # Any delta above this is considered critical.
            threshold_value = max(
                np.percentile(positive_deltas, delta_percentile_threshold), # Threshold at the Xth percentile
                min_positive_delta,
            )

        for i in range(n_sentences):
            # A sentence is critical if its delta is greater than or equal to the threshold
            # and also strictly greater than the min_positive_delta (to ensure it's meaningfully positive)
            if deltas[i] >= threshold_value and deltas[i] > min_positive_delta:
                predicted_labels[i] = "yes"

    # --- Format Output ---
    out_example = data_example.copy()
    updated_sentences = []
    for i, s_data_original in enumerate(out_example["sentences"]):
        s_data = s_data_original.copy()
        s_data["predicted"] = predicted_labels[i] if i < len(predicted_labels) else "no"
        updated_sentences.append(s_data)
    out_example["sentences"] = updated_sentences

    return out_example


# --- Example Usage ---
if __name__ == "__main__":
    # 1. Load Model and Tokenizer
    parser = argparse.ArgumentParser(description="Run sentence importance inference with TextProbNet (model3)")
    parser.add_argument("model_path", type=str, help="Path to the directory containing the saved model (output of model.save_pretrained) and tokenizer files.")
    args = parser.parse_args()

    model_path = args.model_path
    if not os.path.isdir(model_path): # Check if it's a directory
        print(f"Error: Model path {model_path} is not a directory or does not exist.")
        print("Please provide the path to the directory where model and tokenizer were saved.")
        exit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(f"Tokenizer loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading tokenizer from {model_path}: {e}")
        print(f"Ensure tokenizer files (tokenizer.json, etc.) are present in {model_path}, or that {model_path} can be resolved by Hugging Face Hub if it's a model ID.")
        exit()

    try:
        # Load the model using the from_pretrained method defined in model3.TextProbNet
        # This method handles loading the custom_config.json and instantiating the model correctly.
        model_instance = TextProbNet.from_pretrained(model_path)
        print(f"Model loaded successfully from {model_path} using TextProbNet.from_pretrained.")
    except FileNotFoundError as e:
        print(f"Error: Model file (pytorch_model.bin) or custom_config.json not found in {model_path}. {e}")
        print("Please ensure the model was saved using model.save_pretrained() and the path is correct.")
        exit()
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        print("Ensure model3.py is accessible (in PYTHONPATH or same directory), and the saved model is compatible.")
        # import traceback # Optional: for more detailed error
        # print(traceback.format_exc())
        exit()

    model_instance.to(device)
    model_instance.eval()

    inference_data_example = {
        "question": "What are the names of the current members of American heavy metal band who wrote the music for Hurt Locker The Musical?",
        "full_context": "Metallica is an American heavy metal band based in San Rafael, California. The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper. Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo. Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
        "sentences": [
            {
                "sentence": "Metallica is an American heavy metal band based in San Rafael, California.",
                "label": "no", # Ground truth, not used by this inference script directly for prediction
            },
            {
                "sentence": "The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper.",
                "label": "no",
            },
            {
                "sentence": "Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo.",
                "label": "yes",
            },
            {
                "sentence": "Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
                "label": "no",
            },
        ],
    }

    # 3. Run Inference with Percentile Threshold
    # If delta_percentile_threshold = 75.0, it means sentences whose delta scores are in the
    # top 25% (i.e., >= 75th percentile of positive deltas) are marked critical.
    percentile_thresh = 75.0  # Consider deltas >= 75th percentile of positive deltas as critical
    min_delta = 0.01      # Only consider sentences if delta > 0.01 (score drop is meaningful)

    result_example = run_inference(
        data_example=inference_data_example,
        model=model_instance,
        tokenizer=tokenizer,
        device=device,
        max_length=512, # Adjusted for common BERT-style models, can be up to model's capacity
        delta_percentile_threshold=percentile_thresh,
        min_positive_delta=min_delta,
    )

    # 4. Print Result
    print(
        f"\n--- Result (Sentences with delta score >= {percentile_thresh:.0f}-th percentile of positive deltas are 'yes') ---"
    )
    print(json.dumps(result_example, indent=2))