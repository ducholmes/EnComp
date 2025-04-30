import torch
import torch.nn as nn
from transformers import AutoTokenizer
import json
from typing import Dict, Any

import numpy as np  # For percentile calculation
import os
import argparse

from model2 import TextProbNet  # Or your simplified model class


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
    Runs inference on a single data example using a simplified model,
    and predicts critical sentences based on a percentile threshold.

    Args:
        data_example (Dict[str, Any]): Input dictionary ('question', 'full_context', 'sentences').
        model (nn.Module): The trained model instance.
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
    model.to(device)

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
        ctx_minus_i = full_context_txt.replace(sentence_to_remove, "").strip()
        texts_to_tokenize.append((question, ctx_minus_i))
        context_map[len(texts_to_tokenize) - 1] = i + 1

    tokenized_inputs = tokenizer(
        texts_to_tokenize,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # --- Step 1 (cont.): Run N+1 forward passes ---
    probabilities = {}
    with torch.no_grad():
        for i in range(tokenized_inputs["input_ids"].shape[0]):
            input_ids = tokenized_inputs["input_ids"][i : i + 1].to(device)
            attention_mask = tokenized_inputs["attention_mask"][i : i + 1].to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)

            if isinstance(output, tuple):
                prob_or_logit = output[0]
            else:
                prob_or_logit = output

            if torch.any(prob_or_logit < 0) or torch.any(prob_or_logit > 1):
                prob = torch.sigmoid(prob_or_logit)
            else:
                prob = prob_or_logit

            context_type = context_map[i]
            probabilities[context_type] = prob.item()

    # --- Step 2: Calculate Delta_i scores ---
    p0 = probabilities.get(0)
    if p0 is None:
        print(
            f"Warning: Could not get p0 for {data_example.get('question')}. Assigning 'no' to all."
        )
        out_example = data_example.copy()
        for s_data in out_example["sentences"]:
            s_data["predicted"] = "no"
        return out_example

    deltas = {}
    for i in range(n_sentences):
        p_i_plus_1 = probabilities.get(i + 1)
        if p_i_plus_1 is None:
            print(
                f"Warning: Missing p_{i+1} for {data_example.get('question')}. Assigning 'no' to all."
            )
            out_example = data_example.copy()
            for s_data in out_example["sentences"]:
                s_data["predicted"] = "no"
            return out_example
        deltas[i] = p0 - p_i_plus_1

    # --- Step 3 & 4: Decision Logic (Percentile Threshold) ---
    predicted_labels = ["no"] * n_sentences
    if deltas:
        delta_values = list(deltas.values())
        positive_deltas = [d for d in delta_values if d > min_positive_delta]

        threshold_value = min_positive_delta
        if positive_deltas:
            threshold_value = max(
                np.percentile(positive_deltas, 100.0 - delta_percentile_threshold),
                min_positive_delta,
            )

        for i in range(n_sentences):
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
    parser = argparse.ArgumentParser(description="Run sentence importance inference")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint")
    args = parser.parse_args()

    model_path = args.model_path  # Model checkpoint path passed as argument
    if not os.path.exists(model_path):
        print(f"Error: Model checkpoint not found at {model_path}")
        print("Please train/save a model or update the path.")
        exit()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    try:
        # Try loading assuming the class definition still exists (even if not used fully)
        model_instance = TextProbNet()  # Or your simplified class name
        model_instance.load_state_dict(
            torch.load(
                os.path.join(model_path, "pytorch_model.bin"), map_location=device
            )
        )
        print("Loaded model using TextProbNet class structure.")
    except Exception as e:
        print(f"Could not load model using TextProbNet structure: {e}")
        print("Ensure your model loading code matches your simplified architecture.")
        exit()

    model_instance.to(device)
    model_instance.eval()

    inference_data_example = {
        "question": "What are the names of the current members of  American heavy metal band who wrote the music for  Hurt Locker The Musical?",
        "full_context": "Metallica is an American heavy metal band based in San Rafael, California. The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper. Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo. Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
        "sentences": [
            {
                "sentence": "Metallica is an American heavy metal band based in San Rafael, California.",
                "label": "no",
                "soft": "no",
            },
            {
                "sentence": "The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper.",
                "label": "no",
                "soft": "no",
            },
            {
                "sentence": "Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo.",
                "label": "yes",
                "soft": "no",
            },
            {
                "sentence": "Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
                "label": "no",
                "soft": "no",
            },
        ],
    }

    # 3. Run Inference with Percentile Threshold
    # e.g., Mark sentences with delta scores in the top 25% (percentile > 75) as critical
    percentile_thresh = 75.0
    min_delta = 0.01  # Only consider sentences if delta > 0.01

    result_example = run_inference(
        data_example=inference_data_example,
        model=model_instance,
        tokenizer=tokenizer,
        device=device,
        max_length=1600,
        delta_percentile_threshold=percentile_thresh,
        min_positive_delta=min_delta,
        # period_token_ids is no longer needed
    )

    # 4. Print Result
    print(
        f"\n--- Result (Top {100-percentile_thresh:.0f}% Delta Threshold) ---"
    )
    print(json.dumps(result_example, indent=2))
