import torch
import torch.nn as nn
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List, Tuple

import numpy as np
import os
import argparse

from model3 import TextProbNet # Ensure model3.py is accessible

# Modified run_inference to handle a batch of data examples
def run_inference(
    data_examples: List[Dict[str, Any]], # Accept a list of examples
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Runs inference on a batch of data examples using TextProbNet (from model3.py),
    and predicts critical sentences based on a percentile threshold of scores.

    Args:
        data_examples (List[Dict[str, Any]]): A list of input dictionaries
                                              ('question', 'full_context', 'sentences').
        model (nn.Module): The trained model instance (TextProbNet from model3.py).
        tokenizer (AutoTokenizer): The tokenizer instance.
        device (torch.device): The device to run inference on (cpu or cuda).
        max_length (int): Maximum sequence length for the tokenizer.
        delta_percentile_threshold (float): The percentile (0-100) of positive delta scores
                                            to use as a threshold for each example.
        min_positive_delta (float): Minimum positive delta required to be considered critical.

    Returns:
        List[Dict[str, Any]]: A list of processed dictionaries, each being a copy
                              of the input dictionary with an added 'predicted'
                              field ('yes'/'no') in each sentence entry.
    """
    model.eval()
    model.to(device) # Ensure model is on the correct device

    all_texts_to_tokenize: List[Tuple[str, str]] = []
    # Maps index in `all_texts_to_tokenize` to (example_index, context_type)
    # context_type 0: full context, context_type i+1: context minus sentence i
    batch_map: List[Tuple[int, int]] = []
    example_sentence_counts: List[int] = []

    # --- Step 1: Prepare inputs for the entire batch ---
    for example_index, data_example in enumerate(data_examples):
        question = data_example["question"]
        full_context_txt = data_example["full_context"]
        sentences_data = data_example.get("sentences", []) # Handle cases with no sentences
        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        n_sentences = len(sentence_texts)
        example_sentence_counts.append(n_sentences)

        if n_sentences == 0:
            # If no sentences, add question+full_context but no delta calculations later
             all_texts_to_tokenize.append((question, full_context_txt))
             batch_map.append((example_index, 0)) # Map to full context (context_type 0)
             continue


        # Input 0: (query, full_context) for this example
        all_texts_to_tokenize.append((question, full_context_txt))
        batch_map.append((example_index, 0)) # Map to full context (context_type 0)

        # Inputs 1 to N: (query, full_context \setminus sentence_i) for this example
        for i in range(n_sentences):
            sentence_to_remove = sentence_texts[i]
            temp_full_context = full_context_txt

            # Create context by removing only the first occurrence
            start_index = temp_full_context.find(sentence_to_remove)
            if start_index != -1:
                 ctx_minus_i = temp_full_context[:start_index] + temp_full_context[start_index + len(sentence_to_remove):]
                 ctx_minus_i = ctx_minus_i.strip()
            else:
                # Fallback if sentence not found
                ctx_minus_i = " ".join([s for idx, s in enumerate(sentence_texts) if idx != i]).strip()

            # Use full_context_txt if ctx_minus_i is empty after removal
            all_texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt))
            batch_map.append((example_index, i + 1)) # Map to sentence i (context_type i+1)


    # --- Step 1 (cont.): Run batched forward pass ---
    output_scores: Dict[Tuple[int, int], float] = {} # Maps (example_index, context_type) to score

    if all_texts_to_tokenize: # Only tokenize and run model if there are inputs
        tokenized_inputs = tokenizer(
            all_texts_to_tokenize,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        with torch.no_grad():
            input_ids = tokenized_inputs["input_ids"].to(device)
            attention_mask = tokenized_inputs["attention_mask"].to(device)

            # The model from model3.py returns (scores, avg_attention_weights)
            # We are interested in the scores (output[0])
            # The model should handle batched inputs directly
            output_tuple = model(input_ids=input_ids, attention_mask=attention_mask)
            batched_scores = output_tuple[0] # This is a tensor of GELU-activated scores

        # Map batched scores back to individual examples and context types
        for i, score in enumerate(batched_scores.tolist()):
             example_index, context_type = batch_map[i]
             output_scores[(example_index, context_type)] = score

    # --- Step 2: Calculate Delta_i scores and apply decision logic per example ---
    processed_examples = []
    current_text_to_tokenize_idx = 0 # To keep track of inputs processed

    for example_index, data_example in enumerate(data_examples):
        out_example = data_example.copy()
        sentences_data = out_example.get("sentences", [])
        n_sentences = len(sentences_data)

        if n_sentences == 0:
             out_example["sentences"] = []
             processed_examples.append(out_example)
             # Advance the input index past the single full context input for this example
             current_text_to_tokenize_idx += 1
             continue

        s0 = output_scores.get((example_index, 0)) # s0 is the score with the full context

        deltas = {}
        # Start from 1 because context_type 0 is s0
        for i in range(n_sentences):
            s_i_plus_1 = output_scores.get((example_index, i + 1)) # Score with sentence i removed

            if s0 is None or s_i_plus_1 is None:
                # Handle missing scores - assign 'no' to all sentences for this example
                print(
                    f"Warning: Could not get s0 or s_{i+1} for example index {example_index}. Assigning 'no' to all sentences in this example."
                )
                for s_data in sentences_data:
                    s_data["predicted"] = "no"
                deltas = {} # Clear deltas to skip thresholding
                break # Move to the next example

            deltas[i] = s0 - s_i_plus_1 # Delta measures the drop in score when sentence i is removed

        # --- Step 3 & 4: Decision Logic (Percentile Threshold) per example ---
        predicted_labels = ["no"] * n_sentences
        if deltas: # Only proceed if deltas were calculated successfully for this example
            delta_values = list(deltas.values())
            positive_deltas = [d for d in delta_values if d > min_positive_delta]

            threshold_value = min_positive_delta # Default threshold
            if positive_deltas:
                # Calculate threshold based on the percentile of POSITIVE deltas
                # Using delta_percentile_threshold directly as the percentile rank
                threshold_value = max(
                    np.percentile(positive_deltas, delta_percentile_threshold),
                    min_positive_delta,
                )

            for i in range(n_sentences):
                # A sentence is critical if its delta is greater than or equal to the threshold
                # and also strictly greater than the min_positive_delta
                if deltas[i] >= threshold_value and deltas[i] > min_positive_delta:
                    predicted_labels[i] = "yes"

        # --- Format Output for this example ---
        updated_sentences = []
        for i, s_data_original in enumerate(sentences_data):
            s_data = s_data_original.copy()
            s_data["predicted"] = predicted_labels[i] if i < len(predicted_labels) else "no"
            updated_sentences.append(s_data)
        out_example["sentences"] = updated_sentences

        processed_examples.append(out_example)

    return processed_examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sentence importance inference with TextProbNet (model3)")
    parser.add_argument("model_path", type=str, help="Path to the directory containing the saved model (output of model.save_pretrained) and tokenizer files.")
    parser.add_argument("--data_file", type=str, help="Optional path to a JSON data file containing a list of examples for batch inference.", default=None)
    args = parser.parse_args()

    model_path = args.model_path
    if not os.path.isdir(model_path):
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
        model_instance = TextProbNet.from_pretrained(model_path)
        print(f"Model loaded successfully from {model_path} using TextProbNet.from_pretrained.")
    except FileNotFoundError as e:
        print(f"Error: Model file (pytorch_model.bin) or custom_config.json not found in {model_path}. {e}")
        print("Please ensure the model was saved using model.save_pretrained() and the path is correct.")
        exit()
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        print("Ensure model3.py is accessible (in PYTHONPATH or same directory), and the saved model is compatible.")
        exit()

    model_instance.to(device)
    model_instance.eval()

    # Prepare data for inference - use the provided file if available, otherwise use the single example
    if args.data_file:
        print(f"Loading data from {args.data_file} for batch inference.")
        try:
            with open(args.data_file, 'r', encoding='utf-8') as f:
                inference_data = json.load(f)
            if not isinstance(inference_data, list):
                 print(f"Error: Data file {args.data_file} should contain a list of examples.")
                 exit()
            print(f"Loaded {len(inference_data)} examples.")
        except FileNotFoundError:
             print(f"Error: Data file not found at {args.data_file}")
             exit()
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from {args.data_file}")
            exit()
        except Exception as e:
            print(f"Error loading data from {args.data_file}: {e}")
            exit()
    else:
        print("No data file specified. Running inference on the single hardcoded example.")
        inference_data = [{
            "question": "What are the names of the current members of American heavy metal band who wrote the music for Hurt Locker The Musical?",
            "full_context": "Metallica is an American heavy metal band based in San Rafael, California. The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper.\nMetallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo.\nGuitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
            "sentences": [
                {"sentence": "Metallica is an American heavy metal band based in San Rafael, California.", "label": "no"},
                {"sentence": "The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper.", "label": "no"},
                {"sentence": "Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo.", "label": "yes"},
                {"sentence": "Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.", "label": "no"},
            ],
        }]

    # 3. Run Inference with Percentile Threshold (now on a list of examples)
    # You can adjust these parameters as needed
    percentile_thresh = 75.0
    min_delta = 0.01
    max_length = 512 # Ensure this matches your model's capacity

    # Pass the list of examples to run_inference
    results = run_inference(
        data_examples=inference_data,
        model=model_instance,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
        delta_percentile_threshold=percentile_thresh,
        min_positive_delta=min_delta,
    )

    # 4. Print Result (for the batch)
    print(
        f"\n--- Results (Sentences with delta score >= {percentile_thresh:.0f}-th percentile of positive deltas are 'yes') ---"
    )
    # Print results for each example in the batch
    for i, result_example in enumerate(results):
        print(f"\n--- Example {i+1} ---")
        print(json.dumps(result_example, indent=2))
