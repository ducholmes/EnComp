import json
import argparse
import os
import time
import gc
import torch
from typing import List, Dict, Any, Tuple, Optional
from tqdm import tqdm
import warnings
from concurrent.futures import ProcessPoolExecutor

from transformers import AutoTokenizer, AutoModelForCausalLM

from model3 import TextProbNet
from compress import QueryAwareCompressor
from infer_m3 import (
    DEFAULT_COMPRESS_STRATEGY,
    DEFAULT_HARD_GATE,
    DEFAULT_MIN_DELTA,
    DEFAULT_RECALL_MAX_KEEP_RATIO,
    DEFAULT_RECALL_MIN_KEEP,
    DEFAULT_RECALL_MIN_KEEP_RATIO,
    DEFAULT_T_DOC,
    STRATEGY_CHOICES,
)
from utils import (
    print_evaluation_results,
    format_prompt,
    generate_answers_api,
    evaluate_batch,
    preprocess_contexts,
    count_tokens,
    format_segments_for_reader,
    load_spacy_pipeline,
)

warnings.filterwarnings("ignore")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
MAX_OUT_LENGTH = 512
MAX_IN_LENGTH = 10240
PREPROCESS_WORKERS_ENV = "END2END_PREPROCESS_WORKERS"
DEFAULT_PREPROCESS_WORKER_CAP = 16
BYTES_PER_GIB = 1024 ** 3


def parse_visible_cuda_devices(raw_value: Optional[str]) -> Optional[List[str]]:
    """Parse CUDA_VISIBLE_DEVICES into normalized entries."""
    if raw_value is None:
        return None

    cleaned = raw_value.strip()
    if cleaned == "" or cleaned == "-1":
        return []

    return [entry.strip() for entry in cleaned.split(",") if entry.strip()]


def get_reader_attn_candidates(reader_model_name: str, device_type: str) -> List[str]:
    """Return reader attention implementations ordered by preference."""
    if device_type != "cuda":
        return ["eager"]
    if "gemma" in reader_model_name.lower():
        return ["sdpa", "eager"]
    return ["flash_attention_2", "sdpa", "eager"]


def cleanup_failed_cuda_load():
    """Free partial CUDA allocations after a failed model load attempt."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_preprocess_worker_count() -> int:
    """Keep preprocessing parallelism useful without oversubscribing the machine."""
    available_workers = max(1, (os.cpu_count() or 2) - 2)
    worker_cap = DEFAULT_PREPROCESS_WORKER_CAP
    raw_worker_cap = os.environ.get(PREPROCESS_WORKERS_ENV)

    if raw_worker_cap:
        try:
            worker_cap = int(raw_worker_cap)
            if worker_cap <= 0:
                raise ValueError
        except ValueError:
            warnings.warn(
                f"Ignoring invalid {PREPROCESS_WORKERS_ENV}={raw_worker_cap!r}; "
                f"using default cap {DEFAULT_PREPROCESS_WORKER_CAP}."
            )
            worker_cap = DEFAULT_PREPROCESS_WORKER_CAP

    return min(available_workers, worker_cap)


def resolve_reader_input_device(model, fallback_device: torch.device) -> torch.device:
    """Infer the device where generation inputs should be placed."""
    hf_device_map = getattr(model, "hf_device_map", None)
    if not hf_device_map:
        return fallback_device

    preferred_device = None
    for value in hf_device_map.values():
        if isinstance(value, int):
            return torch.device(f"cuda:{value}")
        if isinstance(value, str):
            if value.startswith("cuda"):
                return torch.device(value)
            if value == "cpu" and preferred_device is None:
                preferred_device = torch.device("cpu")

    return preferred_device or fallback_device


def build_sharded_reader_max_memory(num_gpus: int, reserve_gib: float = 2.0) -> Dict[int, str]:
    """Leave a little VRAM headroom on each visible GPU for generation cache."""
    max_memory = {}
    reserve_bytes = int(reserve_gib * (1024 ** 3))

    for device_idx in range(num_gpus):
        total_memory = torch.cuda.get_device_properties(device_idx).total_memory
        usable_memory = max(1024 ** 3, total_memory - reserve_bytes)
        max_memory[device_idx] = f"{usable_memory // (1024 ** 2)}MiB"

    return max_memory


def select_best_single_reader_gpu(num_gpus: int) -> int:
    """Pick the visible GPU with the most VRAM for single-GPU reader loading."""
    if num_gpus <= 0:
        raise ValueError("No visible CUDA devices available")

    return max(
        range(num_gpus),
        key=lambda device_idx: torch.cuda.get_device_properties(device_idx).total_memory,
    )


def reset_cuda_peak_vram_stats() -> None:
    """Reset CUDA allocator peak stats after model placement is finalized."""
    if not torch.cuda.is_available():
        return

    if torch.cuda.is_initialized():
        torch.cuda.synchronize()

    for device_idx in range(torch.cuda.device_count()):
        if torch.cuda.memory_reserved(device_idx) > 0:
            torch.cuda.reset_peak_memory_stats(device_idx)


def print_peak_vram_usage(cuda_visible_devices: Optional[List[str]] = None) -> None:
    """Report the peak PyTorch CUDA memory reserved during the measured run."""
    if not torch.cuda.is_available():
        print("Peak VRAM Usage: N/A (CUDA unavailable)")
        return

    if torch.cuda.is_initialized():
        torch.cuda.synchronize()

    per_device_stats = []
    for device_idx in range(torch.cuda.device_count()):
        peak_reserved = max(
            torch.cuda.max_memory_reserved(device_idx),
            torch.cuda.memory_reserved(device_idx),
        )
        peak_allocated = max(
            torch.cuda.max_memory_allocated(device_idx),
            torch.cuda.memory_allocated(device_idx),
        )
        if peak_reserved == 0 and peak_allocated == 0:
            continue

        physical_device = (
            cuda_visible_devices[device_idx]
            if cuda_visible_devices and device_idx < len(cuda_visible_devices)
            else str(device_idx)
        )
        per_device_stats.append(
            {
                "device_idx": device_idx,
                "physical_device": physical_device,
                "peak_reserved_gb": peak_reserved / BYTES_PER_GIB,
                "peak_allocated_gb": peak_allocated / BYTES_PER_GIB,
            }
        )

    if not per_device_stats:
        print("Peak VRAM Usage: 0.00 GB")
        return

    peak_reserved_gb = max(item["peak_reserved_gb"] for item in per_device_stats)
    peak_allocated_gb = max(item["peak_allocated_gb"] for item in per_device_stats)
    print(f"Peak VRAM Usage: {peak_reserved_gb:.2f} GB")
    print(f"Peak VRAM Allocated: {peak_allocated_gb:.2f} GB")

    if len(per_device_stats) > 1:
        total_peak_reserved_gb = sum(item["peak_reserved_gb"] for item in per_device_stats)
        print(f"Sum of Per-GPU Peak VRAM Usage: {total_peak_reserved_gb:.2f} GB")
        for item in per_device_stats:
            print(
                f"GPU {item['device_idx']} (physical device {item['physical_device']}) "
                f"Peak VRAM: {item['peak_reserved_gb']:.2f} GB reserved, "
                f"{item['peak_allocated_gb']:.2f} GB allocated"
            )

# Load spaCy model for sentence segmentation - optimize with disabled components
SPACY_EXCLUDE = ['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec', 'attribute_ruler']
nlp = load_spacy_pipeline(
    preferred_models=["en_core_web_md", "en_core_web_sm"],
    exclude=SPACY_EXCLUDE,
)

def preprocess_single_question(question_data_with_k):
    """Preprocess contexts for a single question. Used for parallel processing."""
    question_data, k = question_data_with_k

    local_nlp = load_spacy_pipeline(
        preferred_models=["en_core_web_md", "en_core_web_sm"],
        exclude=SPACY_EXCLUDE,
    )
    return preprocess_contexts(question_data, k, local_nlp)

class EndToEndPipeline:
    def __init__(
        self,
        compressor_model_path: Optional[str] = None,
        reader_model_name: str = None,
        k: int = 10,
        t_doc: float = DEFAULT_T_DOC,
        min_delta: float = DEFAULT_MIN_DELTA,
        reader_batch_size: int = 8,
        use_auto_dtype: bool = False,
        api_model: str = None,
        use_raw: bool = False,
        hard_gate: bool = DEFAULT_HARD_GATE,
        compress_strategy: str = DEFAULT_COMPRESS_STRATEGY,
        recall_min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
        recall_max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
        recall_min_keep: int = DEFAULT_RECALL_MIN_KEEP,
    ):
        self.k = k
        self.reader_batch_size = reader_batch_size  # Used as batch size for local model OR thread count for API
        self.use_api = api_model is not None
        self.api_model = api_model
        self.use_raw = use_raw  # Skip compression if True
        self.hard_gate = hard_gate
        self.compress_strategy = compress_strategy
        self.cuda_visible_devices_raw = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.cuda_visible_devices = parse_visible_cuda_devices(self.cuda_visible_devices_raw)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.use_multi_gpu = self.num_gpus > 1 and self.device.type == "cuda"
        self.reader_load_mode = "single"
        self.reader_input_device = self.device
        self.reader_single_gpu_index = 0

        if self.cuda_visible_devices is not None and self.device.type == "cuda":
            expected_visible_count = len(self.cuda_visible_devices)
            if expected_visible_count != self.num_gpus:
                raise RuntimeError(
                    "CUDA visibility mismatch detected. "
                    f"CUDA_VISIBLE_DEVICES='{self.cuda_visible_devices_raw}', "
                    f"parsed_count={expected_visible_count}, torch_detected={self.num_gpus}. "
                    "Set CUDA_VISIBLE_DEVICES before launching Python."
                )
        
        if not self.use_api:
            print(f"Using device: {self.device}")
            if self.cuda_visible_devices is not None:
                print(f"CUDA_VISIBLE_DEVICES={self.cuda_visible_devices_raw}")
            print(f"Visible CUDA device count: {self.num_gpus}")
            if self.use_multi_gpu:
                print(f"Multiple visible GPUs detected: {self.num_gpus}")
            print(f"Reader batch size: {self.reader_batch_size}")
        else:
            print(f"Using Vertex AI API with model: {self.api_model}")
            print(f"API parallel threads: {self.reader_batch_size}")
        
        print(f"Compression mode: {'DISABLED (raw contexts)' if self.use_raw else 'ENABLED'}")
        if not self.use_raw:
            print(
                f"Compression strategy: DocFirst/{compress_strategy} "
                f"(t_doc={t_doc}, min_delta={min_delta}, hard_gate={hard_gate}, "
                f"recall_min_keep_ratio={recall_min_keep_ratio}, "
                f"recall_max_keep_ratio={recall_max_keep_ratio}, "
                f"recall_min_keep={recall_min_keep})"
            )
        
        # Load compressor model and tokenizer only if not using raw mode
        if not self.use_raw:
            if not compressor_model_path:
                raise ValueError("--compressor_model_path is required unless --raw is set")

            print("Loading compressor model...")
            config_path = os.path.join(compressor_model_path, "custom_config.json")
            with open(config_path, "r") as f:
                model_config = json.load(f)

            try:
                self.compressor_tokenizer = AutoTokenizer.from_pretrained(
                    compressor_model_path,
                    use_fast=True,
                )
            except Exception:
                self.compressor_tokenizer = AutoTokenizer.from_pretrained(
                    model_config["model_name"],
                    use_fast=True,
                )
            if model_config.get("model_variant", "legacy") == "amortized" and not self.compressor_tokenizer.is_fast:
                raise ValueError(
                    "Amortized checkpoints require a fast tokenizer with offset mappings. "
                    f"Loaded tokenizer from {compressor_model_path} is not fast."
                )

            self.compressor_model = None
            compressor_attn_candidates = ["flash_attention_2", "sdpa", "eager"] if self.device.type == "cuda" else ["eager"]
            last_compressor_error = None
            for attn_impl in compressor_attn_candidates:
                try:
                    self.compressor_model = TextProbNet.from_pretrained(
                        compressor_model_path,
                        num_pooling_heads=model_config.get("num_pooling_heads", 8),
                        attn_implementation=attn_impl,
                    )
                    print(f"Loaded compressor with attn_implementation={attn_impl}")
                    break
                except Exception as exc:
                    last_compressor_error = exc
                    print(f"Compressor load failed with attn_implementation={attn_impl}: {exc}")

            if self.compressor_model is None:
                raise RuntimeError(
                    f"Failed to load compressor checkpoint from {compressor_model_path}"
                ) from last_compressor_error

            self.compressor_model.to(self.device)
            self.compressor_model.eval()
            print(
                f"Compressor model loaded: {self.compressor_model.__class__.__name__} "
                f"(variant={getattr(self.compressor_model, 'model_variant', 'legacy')})"
            )
            
            # Initialize compressor
            self.compressor = QueryAwareCompressor(
                model=self.compressor_model,
                tokenizer=self.compressor_tokenizer,
                t_doc=t_doc,
                min_delta_threshold=min_delta,
                device=self.device,
                hard_gate=hard_gate,
                spacy=nlp,
                strategy_name=compress_strategy,
                recall_min_keep_ratio=recall_min_keep_ratio,
                recall_max_keep_ratio=recall_max_keep_ratio,
                recall_min_keep=recall_min_keep,
            )
        else:
            print("Skipping compressor model loading (raw mode enabled)")
            self.compressor_tokenizer = None
            self.compressor_model = None
            self.compressor = None
        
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
            self.use_auto_dtype = use_auto_dtype
            if self.device.type == "cuda":
                torch_dtype = "auto" if use_auto_dtype else torch.bfloat16
            else:
                torch_dtype = "auto" if use_auto_dtype else torch.float32

            load_plan = []
            if self.device.type == "cuda":
                self.reader_single_gpu_index = select_best_single_reader_gpu(self.num_gpus)
                load_plan.append({
                    "mode": "single",
                    "device_map": {"": self.reader_single_gpu_index},
                    "max_memory": None,
                    "description": f"single visible GPU (cuda:{self.reader_single_gpu_index})",
                })
                if self.use_multi_gpu:
                    load_plan.append({
                        "mode": "sharded",
                        "device_map": "auto",
                        "max_memory": build_sharded_reader_max_memory(self.num_gpus),
                        "description": "shard across visible GPUs",
                    })
            else:
                load_plan.append({
                    "mode": "cpu",
                    "device_map": None,
                    "max_memory": None,
                    "description": "CPU",
                })

            self.reader_model = None
            last_reader_error = None
            for load_attempt in load_plan:
                print(f"Trying reader placement: {load_attempt['description']}")
                for attn_impl in get_reader_attn_candidates(reader_model_name, self.device.type):
                    reader_kwargs = {
                        "torch_dtype": torch_dtype,
                        "trust_remote_code": True,
                        "low_cpu_mem_usage": True,
                        "attn_implementation": attn_impl,
                    }
                    if load_attempt["device_map"] is not None:
                        reader_kwargs["device_map"] = load_attempt["device_map"]
                    if load_attempt["max_memory"] is not None:
                        reader_kwargs["max_memory"] = load_attempt["max_memory"]

                    try:
                        self.reader_model = AutoModelForCausalLM.from_pretrained(
                            reader_model_name,
                            **reader_kwargs,
                        )
                        self.reader_model.eval()
                        self.reader_load_mode = load_attempt["mode"]
                        self.reader_input_device = resolve_reader_input_device(
                            self.reader_model,
                            (
                                torch.device(f"cuda:{self.reader_single_gpu_index}")
                                if self.device.type == "cuda"
                                else self.device
                            ),
                        )
                        print(
                            f"Reader model loaded successfully with attention implementation: {attn_impl} "
                            f"(mode={self.reader_load_mode})"
                        )
                        break
                    except Exception as exc:
                        last_reader_error = exc
                        print(
                            f"Reader load failed for placement={load_attempt['mode']} "
                            f"attn_implementation={attn_impl}: {exc}"
                        )
                        cleanup_failed_cuda_load()

                if self.reader_model is not None:
                    break

            if self.reader_model is None:
                raise RuntimeError(
                    f"Failed to load reader model from {reader_model_name} using the visible device set"
                ) from last_reader_error

            if torch.cuda.is_available():
                if self.reader_load_mode == "sharded":
                    for i in range(self.num_gpus):
                        print(f"GPU {i} Memory allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
                else:
                    selected_visible = (
                        self.cuda_visible_devices[self.reader_single_gpu_index]
                        if self.cuda_visible_devices
                        else str(self.reader_single_gpu_index)
                    )
                    print(
                        f"Reader placed on visible GPU index {self.reader_single_gpu_index} "
                        f"(physical device {selected_visible})"
                    )
                    print(
                        f"GPU Memory allocated: "
                        f"{torch.cuda.memory_allocated(self.reader_single_gpu_index) / 1024**3:.2f} GB"
                    )
        else:
            # Set placeholders for API mode
            self.reader_tokenizer = None
            self.reader_model = None
            self.use_auto_dtype = False

    def preprocess_contexts(self, question_data: Dict) -> List[Dict]:
        """Preprocess contexts for a single question."""
        return preprocess_contexts(question_data, self.k, nlp)

    def compress_contexts(self, batch_questions: List[str], batch_segments: List[List[Dict]]) -> List[List[Dict]]:
        """Compress contexts for a batch of questions. In raw mode, returns original segments."""
        if self.use_raw:
            return batch_segments
        
        # Prepare batch data for compression
        batch_compression_input = [(question, segments) for question, segments in zip(batch_questions, batch_segments)]
        
        # Apply compression
        batch_compressed_results = self.compressor.compress(batch_compression_input, infer_bs=len(batch_questions))
        
        return batch_compressed_results

    def format_prompt(self, question: str, context: str) -> str:
        """Format prompt for both local model and API."""
        return format_prompt(question, context, self.reader_tokenizer, self.use_api)

    def generate_answers_api(self, prompts: List[str]) -> List[str]:
        """Generate answers using Vertex AI API with parallel processing."""
        return generate_answers_api(prompts, self.api_model, self.reader_batch_size, MAX_OUT_LENGTH)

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
            
            inputs = inputs.to(self.reader_input_device)
            
            generate_kwargs = {
                "max_new_tokens": MAX_OUT_LENGTH,
                "temperature": 0.001,
                "top_p": 1.0,
                "do_sample": True,
                "pad_token_id": self.reader_tokenizer.pad_token_id,
                "eos_token_id": self.reader_tokenizer.eos_token_id
            }
            
            with torch.no_grad():
                if not self.use_auto_dtype and torch.cuda.is_available():
                    with torch.autocast(device_type=self.reader_input_device.type, dtype=torch.bfloat16):
                        outputs = self.reader_model.generate(**inputs, **generate_kwargs)
                else:
                    outputs = self.reader_model.generate(**inputs, **generate_kwargs)
            
            input_lengths = [len(inputs.input_ids[j]) for j in range(len(inputs.input_ids))]
            generated_tokens = [outputs[j][input_lengths[j]:] for j in range(len(outputs))]
            
            batch_responses = self.reader_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            batch_responses = [response.strip() for response in batch_responses]
            
            all_responses.extend(batch_responses)
            
        return all_responses

    def preprocess_all_questions(self, questions: List[Dict]) -> List[List[Dict]]:
        """Preprocess all questions in parallel."""
        print("Preprocessing all questions in parallel...")
        
        # Prepare data for parallel processing
        questions_with_k = [(q, self.k) for q in questions]
        
        # Cap workers so multiple concurrent checkpoint runs do not oversubscribe CPU/RAM.
        max_workers = resolve_preprocess_worker_count()
        print(f"Preprocessing workers: {max_workers}")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            preprocessed_segments = list(tqdm(
                executor.map(preprocess_single_question, questions_with_k),
                total=len(questions),
                desc="Preprocessing contexts"
            ))
        
        return preprocessed_segments

    def process_batch(self, batch_questions: List[str], batch_segments: List[List[Dict]], batch_ground_truths: List[Any]) -> Tuple[List[str], List[Any], Dict[str, float]]:
        """Process a batch of questions end-to-end with preprocessed segments."""
        if not (len(batch_questions) == len(batch_segments) == len(batch_ground_truths)):
            raise ValueError(
                f"Batch size mismatch: questions={len(batch_questions)}, "
                f"segments={len(batch_segments)}, ground_truths={len(batch_ground_truths)}"
            )

        # Time compression
        compress_start = time.time()
        compressed_segments_batch = self.compress_contexts(batch_questions, batch_segments)
        compress_time = time.time() - compress_start
        if len(compressed_segments_batch) != len(batch_questions):
            raise ValueError(
                f"Compression output size mismatch: expected {len(batch_questions)}, got {len(compressed_segments_batch)}"
            )
        
        # Pre-allocate lists for better performance
        total_original_tokens = 0
        total_compressed_tokens = 0
        prompts = []
        
        # Combine compression statistics calculation with prompt creation
        for i, (original_segments, processed_segments) in enumerate(zip(batch_segments, compressed_segments_batch)):
            # Count tokens in original segments
            original_text = "\n".join(segment['text'] for segment in original_segments)
            original_tokens = count_tokens(original_text)
            
            processed_segments.sort(key=lambda x: float(x['score']), reverse=True)
            
            # Count tokens in processed segments and create final document
            final_document = format_segments_for_reader(processed_segments)
            processed_tokens = count_tokens(final_document)
            
            total_original_tokens += original_tokens
            total_compressed_tokens += processed_tokens
            
            # Create prompt
            prompt = self.format_prompt(batch_questions[i], final_document)
            prompts.append(prompt)
        
        # Time answer generation
        generate_start = time.time()
        predictions = self.generate_answers(prompts)
        generate_time = time.time() - generate_start
        if len(predictions) != len(batch_questions):
            raise ValueError(
                f"Prediction size mismatch: expected {len(batch_questions)}, got {len(predictions)}"
            )
        
        # Calculate timing info
        batch_size = len(batch_questions)
        timing_info = {
            'compress_time_per_question': compress_time / batch_size,
            'generate_time_per_question': generate_time / batch_size,
            'total_inference_time_per_question': (compress_time + generate_time) / batch_size,
            'original_tokens': total_original_tokens,
            'compressed_tokens': total_compressed_tokens,
            'empty_prediction_count': sum(1 for pred in predictions if not pred.strip()),
        }
        
        return predictions, batch_ground_truths, timing_info

    def evaluate_batch(self, predictions: List[str], ground_truths: List[Any]) -> Dict[str, float]:
        """Evaluate a batch of predictions."""
        return evaluate_batch(predictions, ground_truths)

def main():
    parser = argparse.ArgumentParser(description='End-to-End Query-Aware Compression and Reading Pipeline')
    parser.add_argument('--input', '-i', required=True, help='Input JSON file')
    parser.add_argument('--compressor_model_path', '-cm', help='Path to the compressor model directory; required unless --raw is set')
    parser.add_argument('--reader_model_name', '-rm', default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument('--batch_size', '-b', type=int, default=16, help='Number of queries to process per batch')
    parser.add_argument('--k', '-k', type=int, default=5, help='Top k contexts to process')
    parser.add_argument('--reader_batch_size', '-rb', type=int, default=8, help='Batch size for reader')
    parser.add_argument('--t_doc', type=float, default=DEFAULT_T_DOC, help='DocFirst document probability threshold')
    parser.add_argument('--min_delta', type=float, default=DEFAULT_MIN_DELTA, help='Minimum sentence delta for compression')
    parser.add_argument('--hard_gate', action='store_true', help='Disable DocFirst soft rescue gate')
    parser.add_argument('--soft_gate', action='store_true', help='Deprecated no-op; soft gate is now the default')
    parser.add_argument('--compress_strategy', choices=STRATEGY_CHOICES, default=DEFAULT_COMPRESS_STRATEGY)
    parser.add_argument('--recall_min_keep_ratio', type=float, default=DEFAULT_RECALL_MIN_KEEP_RATIO)
    parser.add_argument('--recall_max_keep_ratio', type=float, default=DEFAULT_RECALL_MAX_KEEP_RATIO)
    parser.add_argument('--recall_min_keep', type=int, default=DEFAULT_RECALL_MIN_KEEP)
    parser.add_argument('--auto_dtype', '-ad', action='store_true', help='Use torch_dtype="auto" for reader model loading')
    parser.add_argument('--api', '-api', type=str, default=None, help='Vertex AI model name. If set, uses API instead of local')
    parser.add_argument('--raw', action='store_true', help='Skip compression and use raw contexts for baseline comparison')

    args = parser.parse_args()

    # Validate arguments
    if args.api is None and args.reader_model_name is None:
        parser.error("Either --reader_model_name or --api must be provided")
    if not args.raw and not args.compressor_model_path:
        parser.error("--compressor_model_path is required unless --raw is set")

    # Initialize pipeline
    pipeline = EndToEndPipeline(
        compressor_model_path=args.compressor_model_path,
        reader_model_name=args.reader_model_name,
        k=args.k,
        t_doc=args.t_doc,
        min_delta=args.min_delta,
        reader_batch_size=args.reader_batch_size,
        use_auto_dtype=args.auto_dtype,
        api_model=args.api,
        use_raw=args.raw,
        hard_gate=args.hard_gate,
        compress_strategy=args.compress_strategy,
        recall_min_keep_ratio=args.recall_min_keep_ratio,
        recall_max_keep_ratio=args.recall_max_keep_ratio,
        recall_min_keep=args.recall_min_keep,
    )
    reset_cuda_peak_vram_stats()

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
    if len(all_preprocessed_segments) != len(questions):
        raise ValueError(
            f"Preprocessing output size mismatch: expected {len(questions)}, got {len(all_preprocessed_segments)}"
        )
    
    # Extract questions and ground truths with list comprehensions (faster)
    all_questions = [item['question'] for item in questions]
    all_ground_truths = [
        item.get('answer') or item.get('answers') 
        for item in questions
    ]
    
    # Validate that all items have answers
    if any(gt is None for gt in all_ground_truths):
        raise ValueError("Some items missing both 'answer' and 'answers' fields")

    print(f"Processing {len(questions)} questions in batches of {args.batch_size}...")

    # Process in batches and accumulate results
    total_em = 0
    total_f1 = 0
    total_count = 0
    
    # Timing accumulators
    total_compress_time = 0
    total_generate_time = 0
    total_inference_time = 0
    
    # Compression statistics accumulators
    total_original_tokens_all = 0
    total_compressed_tokens_all = 0
    total_empty_predictions = 0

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
        
        # Accumulate compression statistics
        total_original_tokens_all += timing_info['original_tokens']
        total_compressed_tokens_all += timing_info['compressed_tokens']
        total_empty_predictions += timing_info['empty_prediction_count']

        if total_count != i + len(batch_questions):
            raise ValueError(
                f"Processed-count mismatch after batch starting at index {i}: "
                f"expected {i + len(batch_questions)}, got {total_count}"
            )

    if total_count != len(questions):
        raise ValueError(
            f"Final processed-count mismatch: expected {len(questions)}, got {total_count}"
        )

    # Calculate final metrics
    final_em = 100.0 * total_em / total_count if total_count > 0 else 0
    final_f1 = 100.0 * total_f1 / total_count if total_count > 0 else 0
    
    # Calculate average timing per question
    avg_compress_time = total_compress_time / total_count if total_count > 0 else 0
    avg_generate_time = total_generate_time / total_count if total_count > 0 else 0
    avg_inference_time = total_inference_time / total_count if total_count > 0 else 0
    
    # Calculate compression rate
    compression_rate = total_compressed_tokens_all / total_original_tokens_all if total_original_tokens_all > 0 else 0

    final_results = {
        'count': total_count,
        'exact_match_percentage': 100.0 * total_em / total_count if total_count > 0 else 0,
        'f1_percentage': 100.0 * total_f1 / total_count if total_count > 0 else 0
    }
    
    print_evaluation_results(final_results, "FINAL EVALUATION RESULTS")
    print()
    print("AVERAGE PROCESSING TIME PER QUESTION:")
    print(f"Compression Time: {avg_compress_time:.4f} seconds")
    print(f"Answer Generation Time: {avg_generate_time:.4f} seconds")
    print(f"Total Inference Time: {avg_inference_time:.4f} seconds")
    print(f"Average Compression Rate: {compression_rate:.3f}")
    print(f"Empty Predictions: {total_empty_predictions}/{total_count}")
    print_peak_vram_usage(pipeline.cuda_visible_devices)
    print("="*80)

if __name__ == "__main__":
    main()
