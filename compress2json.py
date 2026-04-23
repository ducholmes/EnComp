import json
import argparse
import os
import time
import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple
from collections import defaultdict

from transformers import AutoTokenizer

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
from utils import count_tokens, format_segments_for_reader, load_spacy_pipeline


# Load spaCy model for sentence segmentation
SPACY_EXCLUDE = ['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec', 'attribute_ruler']
nlp = load_spacy_pipeline(
    preferred_models=["en_core_web_md", "en_core_web_sm"],
    exclude=SPACY_EXCLUDE,
)

def count_sentences(text: str) -> int:
    """Count the number of sentences in a text using spaCy."""
    doc = nlp(text)
    return len(list(doc.sents))

def get_words(text: str) -> List[str]:
    """Extract words from text using spaCy tokenization."""
    doc = nlp(text)
    return [token.text.lower() for token in doc if token.is_alpha]

def find_overlapping_sequence(text1: str, text2: str) -> Tuple[str, int]:
    """Find the longest overlapping contiguous sequence between two texts."""
    words1 = get_words(text1)
    words2 = get_words(text2)
    
    longest_overlap = ""
    max_length = 0
    
    # Check all possible overlaps
    for i in range(len(words1)):
        for j in range(len(words2)):
            # Find longest common sequence starting at positions i and j
            k = 0
            while (i + k < len(words1) and 
                   j + k < len(words2) and 
                   words1[i + k] == words2[j + k]):
                k += 1
            
            if k > max_length:
                max_length = k
                longest_overlap = " ".join(words1[i:i+k])
    
    return longest_overlap, max_length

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

def merge_overlapping_segments(segments: List[Dict]) -> List[Dict]:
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
                        if count_sentences(merged_text) <= 20:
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

def collect_titles(segments: List[Dict]) -> List[str]:
    """Collect unique titles from segments while preserving rank order."""
    titles = []
    for segment in segments:
        segment_titles = segment.get("titles")
        if segment_titles is None:
            segment_titles = segment.get("title", "")
        if isinstance(segment_titles, str):
            segment_titles = [segment_titles]

        for title in segment_titles:
            title = str(title).strip()
            if title and title not in titles:
                titles.append(title)
    return titles

def group_short_segments(segments: List[Dict]) -> List[Dict]:
    """Group short segments together while keeping long segments separate."""
    long_segments = []
    short_segments = []
    
    for segment in segments:
        sentence_count = count_sentences(segment['text'])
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
        segment_sentences = count_sentences(segment['text'])
        
        if current_sentence_count + segment_sentences <= 12:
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
    titles = collect_titles(segments)

    return {
        'title': "; ".join(titles),
        'titles': titles,
        'text': combined_text,
        'score': str(max_score),
        'hasanswer': any(seg['hasanswer'] for seg in segments)
    }


def compress_contexts_batch(
    questions_data: List[Dict],
    k: int,
    batch_size: int,
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    t_doc: float = DEFAULT_T_DOC,
    min_delta: float = DEFAULT_MIN_DELTA,
    hard_gate: bool = DEFAULT_HARD_GATE,
    compress_strategy: str = DEFAULT_COMPRESS_STRATEGY,
    recall_min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
    recall_max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
    recall_min_keep: int = DEFAULT_RECALL_MIN_KEEP,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """Main function to compress contexts for multiple questions in batches."""
    if not questions_data:
        return [], {
            "total_questions": 0,
            "compression_ratio": 0,
            "total_original_tokens": 0,
            "total_compressed_tokens": 0,
        }

    # Initialize the compressor
    compressor = QueryAwareCompressor(
        model=model,
        tokenizer=tokenizer,
        t_doc=t_doc,
        min_delta_threshold=min_delta,
        device=device,
        hard_gate=hard_gate,
        spacy=nlp,
        strategy_name=compress_strategy,
        recall_min_keep_ratio=recall_min_keep_ratio,
        recall_max_keep_ratio=recall_max_keep_ratio,
        recall_min_keep=recall_min_keep,
    )
    all_results = []
    total_original_tokens = 0
    total_compressed_tokens = 0

    # Process preprocessing for all questions first
    preprocessed_data = []
    for question_data in questions_data:
        # Extract top k contexts
        top_k_contexts = question_data['ctxs'][:k]

        # Step 1: Merge overlapping segments with same title
        merged_segments = merge_overlapping_segments(top_k_contexts)

        # Step 2: Group short segments and separate long segments
        processed_segments = group_short_segments(merged_segments)

        preprocessed_data.append((question_data['question'], processed_segments, question_data))
        original_text = "\n".join(segment['text'] for segment in processed_segments)
        total_original_tokens += count_tokens(original_text)

    # Process in batches for compression
    compression_start = time.time()
    for i in range(0, len(preprocessed_data), batch_size):
        batch = preprocessed_data[i:i + batch_size]

        # Prepare batch data for compression function
        batch_compression_input = [(question, segments) for question, segments, _ in batch]

        # Step 3: Apply compression function - query-aware batch processing
        batch_compressed_results = compressor.compress(batch_compression_input, infer_bs=batch_size)

        # Step 4: Process each result in the batch
        for j, (question, _, original_data) in enumerate(batch):
            compressed_segments = batch_compressed_results[j]

            # Sort by score (high to low) and combine
            compressed_segments.sort(key=lambda x: float(x['score']), reverse=True)

            final_document = format_segments_for_reader(compressed_segments)
            total_compressed_tokens += count_tokens(final_document)

            # Return result with answer preserved
            result = {
                'question': original_data['question'],
                'compressed_document': final_document
            }
            # Add either 'answer' or 'answers' field based on which exists
            if 'answer' in original_data:
                result['answer'] = original_data.get('answer')
            elif 'answers' in original_data:
                result['answers'] = original_data.get('answers')

            all_results.append(result)
    avg_compress_time = (time.time() - compression_start) / len(questions_data)
    print(f"Avg compression time per question: {avg_compress_time*1000:.4f} ms")
    metadata = {
        "total_questions": len(all_results),
        "compression_ratio": (
            total_compressed_tokens / total_original_tokens
            if total_original_tokens > 0 else 0
        ),
        "total_original_tokens": total_original_tokens,
        "total_compressed_tokens": total_compressed_tokens,
    }
    return all_results, metadata


def main():
    parser = argparse.ArgumentParser(description='Compress context segments for questions')
    parser.add_argument('--input', '-i', required=True, help='Input JSON file')
    parser.add_argument('--output', '-o', required=True, help='Output JSON file')
    parser.add_argument('--k', '-k', type=int, default=10, help='Top k contexts to process')
    parser.add_argument('--batch_size', '-b', type=int, default=32, help='Batch size for processing')
    parser.add_argument('--model_path', '-m', required=True, help='Path to the model directory')
    parser.add_argument('--t_doc', type=float, default=DEFAULT_T_DOC, help='DocFirst document probability threshold')
    parser.add_argument('--min_delta', type=float, default=DEFAULT_MIN_DELTA, help='Minimum sentence delta for compression')
    parser.add_argument('--hard_gate', action='store_true', help='Disable DocFirst soft rescue gate')
    parser.add_argument('--compress_strategy', choices=STRATEGY_CHOICES, default=DEFAULT_COMPRESS_STRATEGY)
    parser.add_argument('--recall_min_keep_ratio', type=float, default=DEFAULT_RECALL_MIN_KEEP_RATIO)
    parser.add_argument('--recall_max_keep_ratio', type=float, default=DEFAULT_RECALL_MAX_KEEP_RATIO)
    parser.add_argument('--recall_min_keep', type=int, default=DEFAULT_RECALL_MIN_KEEP)

    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load tokenizer
    print(f"Loading tokenizer from: {args.model_path}")
    try:
        config_path = os.path.join(args.model_path, "custom_config.json")
        with open(config_path, "r") as f:
            model_config = json.load(f)
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        except Exception:
            base_model_name = model_config["model_name"]
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)

        if model_config.get("model_variant", "legacy") == "amortized" and not tokenizer.is_fast:
            raise ValueError(
                "Amortized checkpoints require a fast tokenizer with offset mappings."
            )
    except Exception as e:
        print(f"Error loading tokenizer: {e}. Ensure tokenizer files are present and config is correct.")
        raise e
    # Load model
    try:
        model = None
        load_errors = []
        attn_candidates = ["flash_attention_2", "sdpa", "eager"] if device.type == "cuda" else ["eager"]
        for attn_impl in attn_candidates:
            try:
                model = TextProbNet.from_pretrained(
                    args.model_path,
                    num_pooling_heads=model_config.get("num_pooling_heads", 8),
                    attn_implementation=attn_impl,
                )
                print(f"Model loaded successfully: {model.__class__.__name__} with attn_implementation={attn_impl}")
                break
            except Exception as exc:
                load_errors.append((attn_impl, str(exc)))
                print(f"Model load failed with attn_implementation={attn_impl}: {exc}")

        if model is None:
            raise RuntimeError(f"Could not load model with attention candidates: {load_errors}")
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error: Could not load model from {args.model_path}. {e}")
        raise e

    # Load input data
    questions = []
    with open(args.input, 'r') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                questions.append(json.loads(line))

    # Process all questions in batches
    print(f"Processing {len(questions)} questions with batch size {args.batch_size}...")
    results, compression_metadata = compress_contexts_batch(
        questions,
        args.k,
        args.batch_size,
        model,
        tokenizer,
        device,
        t_doc=args.t_doc,
        min_delta=args.min_delta,
        hard_gate=args.hard_gate,
        compress_strategy=args.compress_strategy,
        recall_min_keep_ratio=args.recall_min_keep_ratio,
        recall_max_keep_ratio=args.recall_max_keep_ratio,
        recall_min_keep=args.recall_min_keep,
    )

    output_payload = {
        "metadata": {
            "input_file": os.path.abspath(args.input),
            "model_path": os.path.abspath(args.model_path),
            "k": args.k,
            **compression_metadata,
        },
        "data": results,
    }

    # Save output
    with open(args.output, 'w') as f:
        json.dump(output_payload, f, indent=2)

    print(f"Completed processing {len(results)} questions")
    print(f"Compression ratio: {compression_metadata['compression_ratio']:.6f}")
    print(f"Output saved to {args.output}")

if __name__ == "__main__":
    main()
