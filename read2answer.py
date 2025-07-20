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

warnings.filterwarnings("ignore")

class LlamaBatchProcessor:
    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                 device: str = "auto", max_length: int = 2048):
        """
        Initialize the Llama model with memory-efficient settings.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ("auto", "cuda", "cpu")
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.max_length = max_length
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading model: {model_name}")
        print(f"Using device: {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        
        self.model.gradient_checkpointing_enable()
        self.model.eval()
        
        print("Model loaded successfully!")
        if torch.cuda.is_available():
            print(f"GPU Memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    def format_prompt(self, question: str, context: str) -> str:
        """
        Format prompt for Llama-3.1 chat template for question answering with context.
        
        Args:
            question: The user's question.
            context: The context for the question.
            
        Returns:
            Formatted prompt string.
        """
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions with the provided context (maybe insufficient). Answer concisely."},
            {"role": "user", "content": f"Context: ```{context}```\nQuestion: {question}\nAnswer:"}
        ]
        
        return self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )

    def process_batch(self, prompts: List[str],
                 batch_size: int = 32,  # Add batch_size parameter
                 max_new_tokens: int = 50,
                 temperature: float = 0.6,
                 top_p: float = 0.9,
                 do_sample: bool = True) -> List[str]:
        """
        Process multiple prompts in smaller batches to manage VRAM.
        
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
        
        print(f"Processing {len(prompts)} prompts in batches of {batch_size}...")
        
        all_responses = []
        total_time = 0
        
        # Process in smaller batches
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(prompts) + batch_size - 1)//batch_size} ({len(batch_prompts)} prompts)...")
            
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False
            ).to(self.device)
            
            start_time = time.time()
            
            with torch.no_grad():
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
            
            batch_time = time.time() - start_time
            total_time += batch_time
            
            input_lengths = [len(inputs.input_ids[j]) for j in range(len(inputs.input_ids))]
            generated_tokens = [outputs[j][input_lengths[j]:] for j in range(len(outputs))]
            
            batch_responses = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            batch_responses = [response.strip() for response in batch_responses]
            
            all_responses.extend(batch_responses)
            
            # Clear cache after each batch to free VRAM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            print(f"Batch completed in {batch_time:.3f} seconds")
        
        print(f"All batches completed in {total_time:.3f} seconds")
        print(f"Average time per prompt: {total_time/len(prompts):.3f} seconds")
        
        if torch.cuda.is_available():
            print(f"GPU Memory used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        
        return all_responses

    def clear_cache(self):
        """Clear GPU cache to free memory."""
        if torch.cuda.is_available():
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
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct", help="HuggingFace model identifier.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use ('auto', 'cuda', 'cpu').")
    parser.add_argument("--batch_size", "-b", type=int, default=48, help="Batch size for processing prompts.")
    parser.add_argument("--output_file", type=str, default=None, help="Path to save the results.")
    args = parser.parse_args()

    processor = LlamaBatchProcessor(model_name=args.model_name, device=args.device)

    with open(args.input_json, 'r') as f:
        qa_data = json.load(f)

    prompts = [processor.format_prompt(item['question'], item['compressed_document']) for item in qa_data]
    ground_truths = extract_ground_truths(qa_data)

    responses = processor.process_batch(prompts=prompts, batch_size=args.batch_size)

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