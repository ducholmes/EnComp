import torch
from transformers import AutoTokenizer, AutoModel
import time
import pandas as pd

# --- Configuration ---
MODERNBERT_MODEL_NAME = "answerdotai/ModernBERT-large"
# Try Gemma 3 1B first, if issues arise, fall back to a more common Gemma 2B
# Ensure you have accepted the terms for Gemma models on Hugging Face and are logged in if necessary.
GEMMA_MODEL_NAME = "google/gemma-3-1b-pt" # or "google/gemma-3-1b-it"
# GEMMA_MODEL_NAME = "google/gemma-2-2b-it" # Fallback if gemma-3-1b has access issues / not yet fully public

# Determine if a GPU is available and set the device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU. Note: GPU is recommended for meaningful speed comparison of these models.")

# Sample texts for testing
SAMPLE_TEXTS = [
    "This is a short sentence.",
    "This is a slightly longer sentence to test tokenization and processing.",
    "The quick brown fox jumps over the lazy dog. " * 5,  # ~50 words
    "The quick brown fox jumps over the lazy dog. " * 20, # ~200 words
    " ".join(["word"] * 100), # 100 words
    " ".join(["word"] * 250), # 250 words
    " ".join(["word"] * 500), # 500 words, to test longer sequences
    " ".join(["A"] * 1000),   # 1000 tokens (approx, depending on tokenizer)
    # A much longer text to push sequence limits (ensure truncation if it exceeds model capacity)
    "This is a very long text. " * 100 + \
    "It is designed to test the feature extraction capabilities of transformer models " * 100 + \
    "on sequences that approach their maximum configured length or a significant portion thereof. " * 100 + \
    "We will observe how ModernBERT and Gemma handle such inputs in terms of processing speed. " * 100 + \
    "The goal is to understand the performance characteristics for feature extraction tasks."  # ~2000 words
]

NUM_WARMUP_RUNS = 3
NUM_BENCHMARK_RUNS = 5

# --- Helper Functions ---

def load_model_and_tokenizer(model_name, device):
    """Loads a model and tokenizer and moves the model to the specified device."""
    print(f"\nLoading tokenizer for {model_name}...")
    try:
        # Some models, especially newer ones like Gemma, might benefit from or require trust_remote_code
        # or specific attention implementations.
        # For Gemma, you might need to be logged in: `huggingface-cli login`
        tokenizer = AutoTokenizer.from_pretrained(model_name) #, trust_remote_code=True if "gemma" in model_name.lower() else False)
    except Exception as e:
        print(f"Error loading tokenizer for {model_name}: {e}")
        print("Trying with trust_remote_code=True")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


    print(f"Loading model {model_name}...")
    try:
        # Add attn_implementation="flash_attention_2" if your setup supports it and you want to test its impact.
        # This requires `flash-attn` to be installed.
        model = AutoModel.from_pretrained(
            model_name,
            # trust_remote_code=True if "gemma" in model_name.lower() else False,
            # attn_implementation="flash_attention_2" # Optional: if flash-attn is installed
        )
    except Exception as e:
        print(f"Error loading model {model_name} with default settings: {e}")
        print("Trying with trust_remote_code=True")
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

    model.to(device)
    model.eval() # Set to evaluation mode
    print(f"{model_name} loaded on {device}.")

    # Set padding token if not set (common for GPT-like models like Gemma)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            print(f"Set tokenizer.pad_token to tokenizer.eos_token ({tokenizer.eos_token}) for {model_name}")
        else:
            # Add a new pad token if neither pad_token nor eos_token exists
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            model.resize_token_embeddings(len(tokenizer)) # Important if you add new tokens
            print(f"Added [PAD] as pad_token for {model_name} and resized model embeddings.")

    return model, tokenizer

def extract_features_and_time(model, tokenizer, text, device, model_name):
    """
    Tokenizes text, extracts features (last_hidden_state) using the model,
    and measures GPU execution time.
    Returns the time taken in milliseconds and the shape of the last hidden state.
    """
    # Tokenize the input text
    max_length = tokenizer.model_max_length
    if "gemma" in model_name.lower() and max_length > 8192:
        max_length = 8192

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    num_tokens = inputs['input_ids'].shape[1]

    if num_tokens > max_length:
        print(f"Warning: Text tokenized to {num_tokens} tokens, which might be longer than effective max length {max_length} for {model_name}.")

    # For accurate GPU timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():  # Disable gradient calculations for inference
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):  # Enable BF16 precision
            start_event.record()
            outputs = model(**inputs)
            end_event.record()

    torch.cuda.synchronize()  # Wait for all GPU operations to complete

    # Extract features
    features = outputs.last_hidden_state
    elapsed_time_ms = start_event.elapsed_time(end_event)

    return elapsed_time_ms, features.shape, num_tokens

# --- Main Benchmarking Logic ---

def run_benchmark(model_name_to_test, texts_to_test, device):
    model, tokenizer = load_model_and_tokenizer(model_name_to_test, device)
    results = []

    print(f"\n--- Benchmarking {model_name_to_test} ---")

    # Warm-up runs
    print(f"Performing {NUM_WARMUP_RUNS} warm-up runs...")
    for _ in range(NUM_WARMUP_RUNS):
        _, _, _ = extract_features_and_time(model, tokenizer, texts_to_test[0], device, model_name_to_test)
    print("Warm-up complete.")

    # Benchmark runs
    for i, text_sample in enumerate(texts_to_test):
        sample_times = []
        features_shape = None
        num_tokens = 0
        # Truncate display of very long texts
        display_text = (text_sample[:100] + '...') if len(text_sample) > 100 else text_sample
        print(f"\nProcessing sample {i+1}/{len(texts_to_test)} (Num tokens will be determined by tokenizer): \"{display_text}\"")

        for run_num in range(NUM_BENCHMARK_RUNS):
            elapsed_time, shape, n_tokens = extract_features_and_time(model, tokenizer, text_sample, device, model_name_to_test)
            sample_times.append(elapsed_time)
            features_shape = shape # Shape should be consistent for the same input
            num_tokens = n_tokens   # Number of tokens for this sample
            # print(f"  Run {run_num+1}/{NUM_BENCHMARK_RUNS}: {elapsed_time:.2f} ms, Tokens: {num_tokens}, Features shape: {features_shape}")


        avg_time = sum(sample_times) / len(sample_times)
        min_time = min(sample_times)
        max_time = max(sample_times)
        std_time = pd.Series(sample_times).std()

        print(f"  Avg time: {avg_time:.2f} ms | Min: {min_time:.2f} ms | Max: {max_time:.2f} ms | Std: {std_time:.2f} ms")
        print(f"  Input tokens: {num_tokens}, Output features shape: {features_shape}")

        results.append({
            "Model": model_name_to_test,
            "Sample Index": i + 1,
            "Text (snippet)": display_text,
            "Num Tokens": num_tokens,
            "Avg Time (ms)": avg_time,
            "Min Time (ms)": min_time,
            "Max Time (ms)": max_time,
            "Std Dev Time (ms)": std_time,
            "Features Shape": features_shape
        })

    # Clear GPU memory by deleting model and tokenizer, and emptying cache
    del model
    del tokenizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f"\nCleaned up resources for {model_name_to_test}.")
    return results

# --- Run the comparison ---
all_results = []

# Benchmark ModernBERT
try:
    results_modernbert = run_benchmark(MODERNBERT_MODEL_NAME, SAMPLE_TEXTS, DEVICE)
    all_results.extend(results_modernbert)
except Exception as e:
    print(f"Could not benchmark ModernBERT: {e}")
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()


# Benchmark Gemma
try:
    results_gemma = run_benchmark(GEMMA_MODEL_NAME, SAMPLE_TEXTS, DEVICE)
    all_results.extend(results_gemma)
except Exception as e:
    print(f"Could not benchmark Gemma ({GEMMA_MODEL_NAME}): {e}")
    print("Please ensure you have accepted Gemma's terms on Hugging Face and are logged in (`huggingface-cli login`).")
    print("You might also need to install `accelerate` or ensure `trust_remote_code=True` is appropriate if errors persist.")
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()


# --- Display Results ---
if all_results:
    df_results = pd.DataFrame(all_results)
    print("\n\n--- Benchmark Summary ---")
    print(df_results.to_string())

    # Pivot for easier comparison
    if len(df_results['Model'].unique()) > 1:
        try:
            pivot_df = df_results.pivot_table(
                index=['Sample Index', 'Text (snippet)', 'Num Tokens'],
                columns='Model',
                values=['Avg Time (ms)', 'Min Time (ms)']
            )
            print("\n\n--- Pivoted Comparison (Avg Time ms) ---")
            print(pivot_df[[col for col in pivot_df.columns if 'Avg Time (ms)' in col[0]]].to_string())
        except Exception as e:
            print(f"Could not create pivot table for detailed comparison: {e}")
else:
    print("\nNo benchmark results to display. An error likely occurred.")

print("\nBenchmark script finished.")