import json
import argparse
import os
import time
import spacy
import torch
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
import regex
import string
import unicodedata
from tqdm import tqdm
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from transformers import AutoTokenizer, AutoModelForCausalLM

from model3 import TextProbNet
from compress import QueryAwareCompressor
from prepare_data.ask_vertex import ask_vertex

warnings.filterwarnings("ignore")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
MAX_OUT_LENGTH = 360
MAX_IN_LENGTH = 9216

# Load spaCy model for sentence segmentation
nlp = spacy.load("en_core_web_sm", exclude=['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec'])
nlp.enable_pipe("senter")

def count_sentences(text: str, nlp_model=None) -> int:
    """Count the number of sentences in a text using spaCy."""
    model = nlp_model if nlp_model else nlp
    doc = model(text)
    return len(list(doc.sents))

def get_words(text: str) -> List[str]:
    """Extract words from text using spaCy tokenization."""
    doc = nlp(text)
    return [token.text.lower() for token in doc if token.is_alpha]

def find_overlap(text1: str, text2: str) -> Tuple[str, int]:
    """
    Finds if the end of text1 overlaps with the beginning of text2, or vice-versa.
    Returns the merged text and the length of the overlap in characters.
    """
    if not text1 or not text2:
        return None, 0

    MIN_OVERLAP_CHARS = 11  # Minimum character overlap to avoid trivial matches

    # 1. Check if end of text1 overlaps with start of text2
    max_overlap_len = min(len(text1), len(text2))
    
    for overlap_len in range(max_overlap_len, MIN_OVERLAP_CHARS - 1, -1):
        text1_suffix = text1[-overlap_len:]
        text2_prefix = text2[:overlap_len]
        
        if text1_suffix == text2_prefix:
            # Found overlap: text1 + remaining part of text2
            merged_text = text1 + text2[overlap_len:]
            return merged_text, overlap_len

    # 2. Check if end of text2 overlaps with start of text1
    for overlap_len in range(max_overlap_len, MIN_OVERLAP_CHARS - 1, -1):
        text2_suffix = text2[-overlap_len:]
        text1_prefix = text1[:overlap_len]
        
        if text2_suffix == text1_prefix:
            # Found overlap: text2 + remaining part of text1
            merged_text = text2 + text1[overlap_len:]
            return merged_text, overlap_len

    return None, 0

def merge_overlapping_segments(segments: List[Dict], nlp_model) -> List[Dict]:
    """Merge segments with same title that have overlapping content at the ends."""
    # Group segments by title
    title_groups = defaultdict(list)
    for segment in segments:
        title_groups[segment['title']].append(segment)
    
    merged_segments = []
    
    for title, group in title_groups.items():
        if len(group) == 1:
            merged_segments.append(group[0])
            continue
        
        # For each title group, try to merge overlapping segments
        unmerged = list(group)
        
        while len(unmerged) > 1:
            merged_any = False
            
            for i in range(len(unmerged)):
                for j in range(i + 1, len(unmerged)):
                    seg1, seg2 = unmerged[i], unmerged[j]
                    
                    # Check for character-level overlap
                    merged_text, overlap_length = find_overlap(seg1['text'], seg2['text'])
                    
                    if overlap_length > 0:
                        # Check sentence count constraint
                        if count_sentences(merged_text, nlp_model) <= 20:
                            # Merge them
                            merged_segment = {
                                'title': title,
                                'text': merged_text,
                                'score': max(float(seg1['score']), float(seg2['score'])),
                                'hasanswer': seg1['hasanswer'] or seg2['hasanswer']
                            }
                            
                            # Remove the two segments and add the merged one
                            unmerged = [s for k, s in enumerate(unmerged) if k != i and k != j]
                            unmerged.append(merged_segment)
                            merged_any = True
                            break
                
                if merged_any:
                    break
            
            if not merged_any:
                break
        
        merged_segments.extend(unmerged)
    
    return merged_segments

def add_title_prefix(segment: Dict) -> Dict:
    """Add title prefix to segment if title is not in the text."""
    if segment['title'].lower() not in segment['text'].lower():
        segment['text'] = f"{segment['title']}: {segment['text']}"
    return segment

def group_short_segments(segments: List[Dict], nlp_model) -> List[Dict]:
    """Group short segments together while keeping long segments separate."""
    long_segments = []
    short_segments = []
    
    for segment in segments:
        sentence_count = count_sentences(segment['text'], nlp_model)
        if sentence_count >= 5:
            long_segments.append(segment)
        else:
            short_segments.append(segment)
    
    # Sort short segments by score (high to low)
    short_segments.sort(key=lambda x: float(x['score']), reverse=True)
    
    # Group short segments
    grouped_segments = []
    current_group = []
    current_sentence_count = 0
    
    for segment in short_segments:
        # Add title prefix if needed
        segment = add_title_prefix(segment)
        
        segment_sentences = count_sentences(segment['text'], nlp_model)
        
        if current_sentence_count + segment_sentences <= 15:
            current_group.append(segment)
            current_sentence_count += segment_sentences
        else:
            # Finalize current group if it has segments
            if current_group:
                grouped_segments.append(create_grouped_segment(current_group))
            
            # Start new group
            current_group = [segment]
            current_sentence_count = segment_sentences
    
    # Add the last group if it has segments
    if current_group:
        grouped_segments.append(create_grouped_segment(current_group))
    
    return long_segments + grouped_segments

def create_grouped_segment(segments: List[Dict]) -> Dict:
    """Create a single segment from a group of segments."""
    if not segments:
        return None

    # Combine texts with appropriate separators
    combined_text = ""
    for i, segment in enumerate(segments):
        if i > 0:
            # Add separator
            if combined_text.rstrip().endswith(('.', '?', '!', ';', ':', ',')):
                combined_text += "\n"
            else:
                combined_text += ".\n"
        combined_text += segment['text']

    # Use the highest score among grouped segments
    max_score = max(float(seg['score']) for seg in segments)

    return {
        'title': segments[0]['title'],  # Use first title or could combine
        'text': combined_text,
        'score': str(max_score),
        'hasanswer': any(seg['hasanswer'] for seg in segments)
    }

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


def preprocess_single_question(question_data_with_k):
        """Preprocess contexts for a single question. Used for parallel processing."""
        question_data, k = question_data_with_k
        
        # Load spaCy model for this process (needed for multiprocessing)
        import spacy
        local_nlp = spacy.load("en_core_web_sm", exclude=['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec'])
        local_nlp.enable_pipe("senter")
        
        # Extract top k contexts
        top_k_contexts = question_data['ctxs'][:k]

        # Step 1: Merge overlapping segments with same title
        merged_segments = merge_overlapping_segments(top_k_contexts, local_nlp)

        # Step 2: Group short segments and separate long segments
        processed_segments = group_short_segments(merged_segments, local_nlp)
        
        return processed_segments

class EndToEndPipeline:
    def __init__(self, compressor_model_path: str, reader_model_name: str = None, 
                 k: int = 10, t_doc: float = 0.12, min_delta: float = 0.01,
                 reader_batch_size: int = 8, use_auto_dtype: bool = False,
                 api_model: str = None):
        self.k = k
        self.reader_batch_size = reader_batch_size  # Used as batch size for local model OR thread count for API
        self.use_api = api_model is not None
        self.api_model = api_model
        
        # Determine device and multi-GPU setup (only needed for local models)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.use_multi_gpu = self.num_gpus > 1 and self.device.type == "cuda"
        
        if not self.use_api:
            print(f"Using device: {self.device}")
            if self.use_multi_gpu:
                print(f"Multi-GPU setup detected: {self.num_gpus} GPUs available")
            print(f"Reader batch size: {self.reader_batch_size}")
        else:
            print(f"Using Vertex AI API with model: {self.api_model}")
            print(f"API parallel threads: {self.reader_batch_size}")
        
        # Load compressor model and tokenizer
        print("Loading compressor model...")
        try:
            config_path = os.path.join(compressor_model_path, "custom_config.json")
            with open(config_path, "r") as f:
                model_config = json.load(f)
            base_model_name = model_config["model_name"]
            self.compressor_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        except Exception as e:
            print(f"Error loading compressor tokenizer: {e}")
            raise e
            
        try:
            self.compressor_model = TextProbNet.from_pretrained(
                compressor_model_path, 
                num_pooling_heads=8,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2"
            )
            self.compressor_model.to(self.device)
            self.compressor_model.eval()
            print(f"Compressor model loaded: {self.compressor_model.__class__.__name__}")
        except Exception as e:
            print(f"Error loading compressor model: {e}")
            raise e
        
        # Initialize compressor
        self.compressor = QueryAwareCompressor(
            model=self.compressor_model,
            tokenizer=self.compressor_tokenizer,
            t_doc=t_doc,
            min_delta_threshold=min_delta,
            device=self.device,
            hard_gate=True,
            spacy=nlp
        )
        
        # Load reader model only if not using API
        if not self.use_api:
            print(f"Loading reader model: {reader_model_name}")
            self.reader_tokenizer = AutoTokenizer.from_pretrained(
                reader_model_name,
                padding_side="left",
                trust_remote_code=True
            )
            
            if self.reader_tokenizer.pad_token is None:
                self.reader_tokenizer.pad_token = self.reader_tokenizer.eos_token
            
            # Set torch dtype based on precision setting
            torch_dtype = "auto" if use_auto_dtype else torch.bfloat16
            
            # Configure device_map for multi-GPU or single GPU
            if self.use_multi_gpu:
                device_map = "auto"  # Automatically distribute across GPUs
            elif self.device.type == "cuda":
                device_map = {"": 0}  # Use first GPU
            else:
                device_map = {"": "cpu"}
            
            # Determine attention implementation based on model type
            if "gemma" in reader_model_name.lower():
                # Use sdpa attention for Gemma models to avoid flash attention issues
                attn_impl = "sdpa"
                print("Detected Gemma model, using sdpa attention!")
            else:
                # Use flash attention for other models if available
                attn_impl = "flash_attention_2" if torch.cuda.is_available() and not use_auto_dtype else "eager"
            
            self.reader_model = AutoModelForCausalLM.from_pretrained(
                reader_model_name,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                attn_implementation=attn_impl
            )
            
            self.reader_model.gradient_checkpointing_enable()
            self.reader_model.eval()
            self.use_auto_dtype = use_auto_dtype
            
            print(f"Reader model loaded successfully with attention implementation: {attn_impl}")
            if torch.cuda.is_available():
                if self.use_multi_gpu:
                    for i in range(self.num_gpus):
                        print(f"GPU {i} Memory allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
                else:
                    print(f"GPU Memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        else:
            # Set placeholders for API mode
            self.reader_tokenizer = None
            self.reader_model = None
            self.use_auto_dtype = False

    def preprocess_contexts(self, question_data: Dict) -> List[Dict]:
        """Preprocess contexts for a single question."""
        # Extract top k contexts
        top_k_contexts = question_data['ctxs'][:self.k]

        # Step 1: Merge overlapping segments with same title
        merged_segments = merge_overlapping_segments(top_k_contexts, nlp)

        # Step 2: Group short segments and separate long segments
        processed_segments = group_short_segments(merged_segments, nlp)
        
        return processed_segments

    def compress_contexts(self, batch_questions: List[str], batch_segments: List[List[Dict]]) -> List[List[Dict]]:
        """Compress contexts for a batch of questions."""
        # Prepare batch data for compression
        batch_compression_input = [(question, segments) for question, segments in zip(batch_questions, batch_segments)]
        
        # Apply compression
        batch_compressed_results = self.compressor.compress(batch_compression_input, infer_bs=len(batch_questions))
        
        return batch_compressed_results

    def format_prompt(self, question: str, context: str) -> str:
        """Format prompt for both local model and API."""
        if self.use_api:
            # Simple format for API
            return f"Context information is: ```{context}```\n\nGiven provided context (might not be sufficient for below query), answer the query without any explanation.\nQuery: `{question}`\nAnswer (in plain text):"
        else:
            # Chat template format for local model
            messages = [
                {"role": "user", "content": f"Context information is: ```{context}```\n\nGiven provided context (might not be sufficient for below query), answer the query without any explanation.\nQuery: `{question}`\nAnswer (in plain text):"}
            ]
            
            return self.reader_tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True,
            )

    def generate_answers_api(self, prompts: List[str]) -> List[str]:
        """Generate answers using Vertex AI API with parallel processing."""
        def call_api_single(prompt):
            try:
                response = ask_vertex(
                    prompt,
                    model=self.api_model,
                    max_output_tokens=MAX_OUT_LENGTH,
                )
                return response if response is not None else ""
            except Exception as e:
                print(f"Error in API call: {e}")
                return ""
        
        # Use ThreadPoolExecutor for parallel API calls
        with ThreadPoolExecutor(max_workers=self.reader_batch_size) as executor:
            responses = list(tqdm(
                executor.map(call_api_single, prompts),
                total=len(prompts),
                desc="Generating answers via API"
            ))
        
        return responses

    def generate_answers(self, prompts: List[str]) -> List[str]:
        """Generate answers using either local model or API."""
        if not prompts:
            return []
        
        if self.use_api:
            return self.generate_answers_api(prompts)
        else:
            return self.generate_answers_local(prompts)

    def generate_answers_local(self, prompts: List[str]) -> List[str]:
        """Generate answers using the local reader model."""
        all_responses = []
        
        # Process in smaller batches for reader
        for i in range(0, len(prompts), self.reader_batch_size):
            batch_prompts = prompts[i:i + self.reader_batch_size]
            
            inputs = self.reader_tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_IN_LENGTH,
                add_special_tokens=False
            )
            
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                if not self.use_auto_dtype and torch.cuda.is_available():
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                        outputs = self.reader_model.generate(
                            **inputs,
                            max_new_tokens=MAX_OUT_LENGTH,
                            temperature=0.1,
                            top_p=1.0,
                            do_sample=True,
                            pad_token_id=self.reader_tokenizer.pad_token_id,
                            eos_token_id=self.reader_tokenizer.eos_token_id
                        )
                else:
                    outputs = self.reader_model.generate(
                        **inputs,
                        max_new_tokens=MAX_OUT_LENGTH,
                        temperature=0.1,
                        top_p=1.0,
                        do_sample=True,
                        pad_token_id=self.reader_tokenizer.pad_token_id,
                        eos_token_id=self.reader_tokenizer.eos_token_id
                    )
            
            input_lengths = [len(inputs.input_ids[j]) for j in range(len(inputs.input_ids))]
            generated_tokens = [outputs[j][input_lengths[j]:] for j in range(len(outputs))]
            
            batch_responses = self.reader_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            batch_responses = [response.strip() for response in batch_responses]
            
            all_responses.extend(batch_responses)
            
            # Clear cache after each batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return all_responses

    def preprocess_all_questions(self, questions: List[Dict]) -> List[List[Dict]]:
        """Preprocess all questions in parallel."""
        print("Preprocessing all questions in parallel...")
        
        # Prepare data for parallel processing
        questions_with_k = [(q, self.k) for q in questions]
        
        # Use ProcessPoolExecutor for CPU-bound preprocessing
        with ProcessPoolExecutor(max_workers=8) as executor:
            preprocessed_segments = list(tqdm(
                executor.map(preprocess_single_question, questions_with_k),
                total=len(questions),
                desc="Preprocessing contexts"
            ))
        
        return preprocessed_segments

    def process_batch(self, batch_questions: List[str], batch_segments: List[List[Dict]], batch_ground_truths: List[Any]) -> Tuple[List[str], List[Any], Dict[str, float]]:
        """Process a batch of questions end-to-end with preprocessed segments."""
        # Time compression
        compress_start = time.time()
        compressed_segments_batch = self.compress_contexts(batch_questions, batch_segments)
        compress_time = time.time() - compress_start
        
        # Phase 2: Generate final documents and create prompts
        prompts = []
        for i, compressed_segments in enumerate(compressed_segments_batch):
            # Sort by score and combine
            compressed_segments.sort(key=lambda x: float(x['score']), reverse=True)
            final_document = "\n".join(segment['text'] for segment in compressed_segments)
            
            # Create prompt
            prompt = self.format_prompt(batch_questions[i], final_document)
            prompts.append(prompt)
        
        # Time answer generation
        generate_start = time.time()
        predictions = self.generate_answers(prompts)
        generate_time = time.time() - generate_start
        
        # Calculate timing info
        batch_size = len(batch_questions)
        timing_info = {
            'compress_time_per_question': compress_time / batch_size,
            'generate_time_per_question': generate_time / batch_size,
            'total_inference_time_per_question': (compress_time + generate_time) / batch_size
        }
        
        return predictions, batch_ground_truths, timing_info

    def evaluate_batch(self, predictions: List[str], ground_truths: List[Any]) -> Dict[str, float]:
        """Evaluate a batch of predictions."""
        total_em = 0
        total_f1 = 0
        
        for pred, gt in zip(predictions, ground_truths):
            total_em += multi_answer_em(pred, gt)
            total_f1 += multi_answer_f1(pred, gt)
        
        return {
            'exact_match': total_em,
            'f1': total_f1,
            'count': len(predictions)
        }

def main():
    parser = argparse.ArgumentParser(description='End-to-End Query-Aware Compression and Reading Pipeline')
    parser.add_argument('--input', '-i', required=True, help='Input JSON file')
    parser.add_argument('--compressor_model_path', '-cm', required=True, help='Path to the compressor model directory')
    parser.add_argument('--reader_model_name', '-rm', default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument('--batch_size', '-b', type=int, default=12, help='Number of queries to process per batch')
    parser.add_argument('--k', '-k', type=int, default=5, help='Top k contexts to process')
    parser.add_argument('--reader_batch_size', '-rb', type=int, default=12, help='Batch size for reader')
    parser.add_argument('--t_doc', type=float, default=0.12, help='t_doc for document compression')
    parser.add_argument('--min_delta', type=float, default=0.01, help='Minimum delta for compression')
    parser.add_argument('--auto_dtype', '-ad', action='store_true', help='Use torch_dtype="auto" for reader model loading')
    parser.add_argument('--api', '-api', type=str, default=None, help='Vertex AI model name. If set, uses API instead of local')

    args = parser.parse_args()

    # Validate arguments
    if args.api is None and args.reader_model_name is None:
        parser.error("Either --reader_model_name or --api must be provided")

    # Initialize pipeline
    pipeline = EndToEndPipeline(
        compressor_model_path=args.compressor_model_path,
        reader_model_name=args.reader_model_name,
        k=args.k,
        t_doc=args.t_doc,
        min_delta=args.min_delta,
        reader_batch_size=args.reader_batch_size,
        use_auto_dtype=args.auto_dtype,
        api_model=args.api
    )

    # Load input data
    questions = []
    with open(args.input, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    print(f"Loaded {len(questions)} questions")
    
    # Preprocess all questions once at the beginning
    all_preprocessed_segments = pipeline.preprocess_all_questions(questions)
    
    # Extract questions and ground truths
    all_questions = [item['question'] for item in questions]
    all_ground_truths = []
    
    for item in questions:
        if 'answer' in item:
            all_ground_truths.append(item['answer'])
        elif 'answers' in item:
            all_ground_truths.append(item['answers'])
        else:
            raise ValueError(f"Item missing both 'answer' and 'answers' fields")

    print(f"Processing {len(questions)} questions in batches of {args.batch_size}...")

    # Process in batches and accumulate results
    total_em = 0
    total_f1 = 0
    total_count = 0
    
    # Timing accumulators
    total_compress_time = 0
    total_generate_time = 0
    total_inference_time = 0

    # Process batches with progress bar
    for i in tqdm(range(0, len(questions), args.batch_size), desc="Processing batches"):
        batch_questions = all_questions[i:i + args.batch_size]
        batch_segments = all_preprocessed_segments[i:i + args.batch_size]
        batch_ground_truths = all_ground_truths[i:i + args.batch_size]
        
        # Process batch end-to-end
        predictions, ground_truths, timing_info = pipeline.process_batch(batch_questions, batch_segments, batch_ground_truths)
        
        # Evaluate batch
        batch_results = pipeline.evaluate_batch(predictions, ground_truths)
        
        # Accumulate results
        total_em += batch_results['exact_match']
        total_f1 += batch_results['f1']
        total_count += batch_results['count']
        
        # Accumulate timing info
        batch_size = len(batch_questions)
        total_compress_time += timing_info['compress_time_per_question'] * batch_size
        total_generate_time += timing_info['generate_time_per_question'] * batch_size
        total_inference_time += timing_info['total_inference_time_per_question'] * batch_size

    # Calculate final metrics
    final_em = 100.0 * total_em / total_count if total_count > 0 else 0
    final_f1 = 100.0 * total_f1 / total_count if total_count > 0 else 0
    
    # Calculate average timing per question
    avg_compress_time = total_compress_time / total_count if total_count > 0 else 0
    avg_generate_time = total_generate_time / total_count if total_count > 0 else 0
    avg_inference_time = total_inference_time / total_count if total_count > 0 else 0

    print("\n" + "="*80)
    print("FINAL EVALUATION RESULTS")
    print("="*80)
    print(f"Total Questions Processed: {total_count}")
    print(f"Exact Match: {final_em:.2f}%")
    print(f"F1 Score: {final_f1:.2f}%")
    print()
    print("AVERAGE PROCESSING TIME PER QUESTION:")
    print(f"Compression Time: {avg_compress_time:.4f} seconds")
    print(f"Answer Generation Time: {avg_generate_time:.4f} seconds")
    print(f"Total Inference Time: {avg_inference_time:.4f} seconds")
    print("="*80)

if __name__ == "__main__":
    main()