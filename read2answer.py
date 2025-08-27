import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time
from typing import List
import warnings
import json
import argparse
from collections import Counter
import regex
import string
import unicodedata
from tqdm import tqdm

warnings.filterwarnings("ignore")

class LlamaBatchProcessor:
    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                 device: str = "auto", max_length: int = 8192, use_fullprec: bool = False,
                 api_model: str = None):
        """
        Initialize the Llama model with memory-efficient settings and multi-GPU support.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ("auto", "cuda", "cpu")
            max_length: Maximum sequence length
            use_full_precision: Use float32 instead of bfloat16
            api_model: Vertex AI model name. If set, uses API instead of local model.
        """
        self.model_name = model_name
        self.max_length = max_length
        self.use_full_precision = use_fullprec
        self.use_api = api_model is not None
        self.api_model = api_model
        
        if self.use_api:
            print(f"Using Vertex AI API with model: {self.api_model}")
            # Import API utilities when needed
            try:
                from utils import generate_answers_api
                self.generate_answers_api = generate_answers_api
            except ImportError:
                raise ImportError("utils module with generate_answers_api function is required for API usage")
            return
        
        # Determine device and multi-GPU setup for local model
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        # Check for multi-GPU setup
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.use_multi_gpu = self.num_gpus > 1 and self.device == "cuda"
        
        print(f"Loading model: {model_name}")
        print(f"Using device: {self.device}")
        if self.use_multi_gpu:
            print(f"Multi-GPU setup detected: {self.num_gpus} GPUs available")
        print(f"Precision: {'float32' if use_fullprec else 'bfloat16'}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Set torch dtype based on precision setting
        torch_dtype = torch.float32 if use_fullprec else torch.bfloat16
        
        # Configure device_map for multi-GPU or single GPU
        if self.use_multi_gpu:
            device_map = "auto"  # Automatically distribute across GPUs
        elif self.device == "cuda":
            device_map = {"": 0}  # Use first GPU
        else:
            device_map = {"": "cpu"}
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() and not use_fullprec else "eager"
        )
        
        self.model.gradient_checkpointing_enable()
        self.model.eval()
        
        print("Model loaded successfully!")
        if torch.cuda.is_available():
            if self.use_multi_gpu:
                for i in range(self.num_gpus):
                    print(f"GPU {i} Memory allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
            else:
                print(f"GPU Memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    def format_prompt(self, question: str, context: str) -> str:
        """
        Format prompt for question answering with context.
        For API: returns plain text prompt
        For local model: returns chat template formatted prompt
        
        Args:
            question: The user's question.
            context: The context for the question.
            
        Returns:
            Formatted prompt string.
        """
        content = f"Context information is: ```{context}```\n\nGiven provided context (might not be sufficient for below query), answer the query without any explanation.\nQuery: `{question}`\nAnswer (in plain text):"
        
        if self.use_api:
            return content
        else:
            messages = [{"role": "user", "content": content}]
            return self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True,
            )

    def process_batch(self, prompts: List[str],
                     batch_size: int = 32,
                     max_new_tokens: int = 60,
                     temperature: float = 0.0001,
                     top_p: float = 1.0,
                     do_sample: bool = True) -> List[str]:
        """
        Process multiple prompts using either API or local model.
        
        Args:
            prompts: List of input prompts.
            batch_size: Number of prompts to process in each batch.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Top-p sampling parameter.
            do_sample: Whether to use sampling.
            
        Returns:
            List of generated responses.
        """
        if not prompts:
            return []
        
        if self.use_api:
            return self._process_batch_api(prompts, batch_size, max_new_tokens)
        else:
            return self._process_batch_local(prompts, batch_size, max_new_tokens, temperature, top_p, do_sample)

    def _process_batch_api(self, prompts: List[str], batch_size: int, max_new_tokens: int) -> List[str]:
        """Process prompts using API."""
        print(f"Processing {len(prompts)} prompts via API in batches of {batch_size}...")
        return self.generate_answers_api(prompts, self.api_model, batch_size, max_new_tokens)

    def _process_batch_local(self, prompts: List[str], batch_size: int, max_new_tokens: int,
                           temperature: float, top_p: float, do_sample: bool) -> List[str]:
        """Process prompts using local model."""
        print(f"Processing {len(prompts)} prompts locally in batches of {batch_size}...")
        
        all_responses = []
        total_time = 0
        
        # Process in smaller batches
        for i in tqdm(range(0, len(prompts), batch_size), desc="Processing batches", leave=False):
            batch_prompts = prompts[i:i + batch_size]
            
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False
            )
            
            # Move inputs to appropriate device
            if self.use_multi_gpu:
                # For multi-GPU, the model will handle device placement
                inputs = inputs.to(self.device)
            else:
                inputs = inputs.to(self.device)
            
            start_time = time.time()
            
            with torch.no_grad():
                # Use autocast only if not using full precision and on CUDA
                if not self.use_full_precision and torch.cuda.is_available():
                    with torch.autocast(device_type=self.device.split(':')[0], dtype=torch.bfloat16):
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            do_sample=do_sample,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id
                        )
                else:
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=do_sample,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
            
            batch_time = time.time() - start_time
            total_time += batch_time
            
            input_lengths = [len(inputs.input_ids[j]) for j in range(len(inputs.input_ids))]
            generated_tokens = [outputs[j][input_lengths[j]:] for j in range(len(outputs))]
            
            batch_responses = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            batch_responses = [response.strip() for response in batch_responses]
            
            all_responses.extend(batch_responses)
            
            # Clear cache after each batch to free VRAM
            if torch.cuda.is_available():
                if self.use_multi_gpu:
                    for gpu_id in range(self.num_gpus):
                        torch.cuda.empty_cache()
                else:
                    torch.cuda.empty_cache()
        
        print(f"All batches completed in {total_time:.3f} seconds")
        print(f"Average time per prompt: {total_time/len(prompts):.3f} seconds")
        
        if torch.cuda.is_available():
            if self.use_multi_gpu:
                for i in range(self.num_gpus):
                    print(f"GPU {i} Memory used: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
            else:
                print(f"GPU Memory used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        
        return all_responses

    def clear_cache(self):
        """Clear GPU cache to free memory."""
        if not self.use_api and torch.cuda.is_available():
            if self.use_multi_gpu:
                for gpu_id in range(self.num_gpus):
                    with torch.cuda.device(gpu_id):
                        torch.cuda.empty_cache()
                print(f"GPU cache cleared for {self.num_gpus} GPUs")
            else:
                torch.cuda.empty_cache()
                print("GPU cache cleared")

def normalize_answer(s):
    """Normalize answer using DPR-style normalization (improved from SQuAD)."""
    def remove_articles(text):
        return regex.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    def normalize_unicode(text):
        return unicodedata.normalize('NFD', text)

    return white_space_fix(remove_articles(remove_punc(lower(normalize_unicode(s)))))

def f1_score(prediction, ground_truth):
    """Calculate F1 score between prediction and a single ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens) if len(prediction_tokens) > 0 else 0
    recall = 1.0 * num_same / len(ground_truth_tokens) if len(ground_truth_tokens) > 0 else 0
    if precision + recall == 0:
        return 0
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def exact_match_score(prediction, ground_truth):
    """Calculate exact match score between prediction and a single ground truth."""
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def multi_answer_em(prediction, ground_truths):
    """Calculate EM score for multiple ground truths - returns max EM."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return max([exact_match_score(prediction, gt) for gt in ground_truths])

def multi_answer_f1(prediction, ground_truths):
    """Calculate F1 score for multiple ground truths - returns max F1."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return max([f1_score(prediction, gt) for gt in ground_truths])

def evaluate(predictions, ground_truths_list):
    """
    Evaluate predictions against ground truths (single or multiple answers per question).
    
    Args:
        predictions: List of predicted answers
        ground_truths_list: List of ground truths (each can be string or list of strings)
    
    Returns:
        Dictionary with exact_match and f1 scores
    """
    f1 = exact_match = total = 0
    
    for prediction, ground_truths in zip(predictions, ground_truths_list):
        total += 1
        exact_match += multi_answer_em(prediction, ground_truths)
        f1 += multi_answer_f1(prediction, ground_truths)
    
    exact_match = 100.0 * exact_match / total if total > 0 else 0
    f1 = 100.0 * f1 / total if total > 0 else 0
    
    return {'exact_match': exact_match, 'f1': f1}

def extract_ground_truths(qa_data):
    """
    Extract ground truths from data, handling both 'answer' and 'answers' fields.
    
    Args:
        qa_data: List of question-answer items
        
    Returns:
        List of ground truths (each can be string or list of strings)
    """
    ground_truths = []
    single_answer_count = 0
    multi_answer_count = 0
    
    for item in qa_data:
        if 'answer' in item:  # Single answer format
            ground_truths.append(item['answer'])
            single_answer_count += 1
            continue
        elif 'answers' in item and item['answers']:  # Multi-answer format
            ground_truths.append(item['answers'])
            multi_answer_count += 1
        else:
            raise ValueError(f"Item missing both 'answer' and 'answers' fields: {item}")
    
    print(f"Found {single_answer_count} single-answer questions and {multi_answer_count} multi-answer questions")
    return ground_truths

def main():
    parser = argparse.ArgumentParser(description="Run Llama-3.1 for Q&A and evaluate with multi-answer support.")
    parser.add_argument("input_json", type=str, help="Path to the input JSON file.")
    parser.add_argument("--model_name", "-m", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct", help="HuggingFace model identifier.")
    parser.add_argument("--device", type=str, default="auto", help="Device to use ('auto', 'cuda', 'cpu').")
    parser.add_argument("--batch_size", "-b", type=int, default=48, help="Batch size for processing prompts.")
    parser.add_argument("--output_file", type=str, default=None, help="Path to save the results.")
    parser.add_argument("--full_precision", "-f", action="store_true", help="Use float32 instead of bfloat16 for full precision.")
    parser.add_argument("--api", "-api", type=str, default=None, help="Vertex AI model name. If set, uses API instead of local model.")
    parser.add_argument("--max_new_tokens", type=int, default=120, help="Maximum new tokens to generate.")
    args = parser.parse_args()

    # Validate arguments
    if args.api is None and args.model_name is None:
        parser.error("Either --model_name or --api must be provided.")

    processor = LlamaBatchProcessor(
        model_name=args.model_name, 
        device=args.device, 
        use_fullprec=args.full_precision,
        api_model=args.api
    )

    with open(args.input_json, 'r') as f:
        qa_data = json.load(f)

    prompts = [processor.format_prompt(item['question'], item['compressed_document']) for item in qa_data]
    ground_truths = extract_ground_truths(qa_data)

    responses = processor.process_batch(
        prompts=prompts, 
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens
    )

    evaluation_results = evaluate(responses, ground_truths)

    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Exact Match: {evaluation_results['exact_match']:.2f}%")
    print(f"F1 Score: {evaluation_results['f1']:.2f}%")
    print("="*80)

    output_data = []
    for i, item in enumerate(qa_data):
        # Format ground truth for output (handle both single and multi-answer)
        if isinstance(ground_truths[i], list):
            gt_display = ground_truths[i]
        else:
            gt_display = [ground_truths[i]]
            
        output_data.append({
            'question': item['question'],
            'context': item['compressed_document'],
            'ground_truths': gt_display,
            'predicted_answer': responses[i],
            'exact_match': multi_answer_em(responses[i], ground_truths[i]),
            'f1_score': multi_answer_f1(responses[i], ground_truths[i])
        })

    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(output_data, f, indent=4)
        print(f"\nResults saved to {args.output_file}")
    
    processor.clear_cache()

if __name__ == "__main__":
    main()