import torch
import torch.nn as nn
from torch.amp import autocast
from transformers import AutoTokenizer
from typing import List, Tuple
from spacy.language import Language
from tqdm import tqdm
from amortized_data import (
    build_amortized_student_batch,
    build_title_context_text,
    resolve_example_title,
)
from infer_m3 import (
    DEFAULT_COMPRESS_STRATEGY,
    DEFAULT_HARD_GATE,
    DEFAULT_RECALL_MAX_KEEP_RATIO,
    DEFAULT_RECALL_MIN_KEEP,
    DEFAULT_RECALL_MIN_KEEP_RATIO,
    build_doc_first_strategy,
)
from utils import join_compressed_sentences

MAX_LENGTH = 2048

# =====================================================================================
# Query-Aware Compressor Class
# =====================================================================================

class QueryAwareCompressor:
    """
    Applies a TextProbNet model to compress paragraphs by retaining only sentences
    classified as critical ('yes') in the context of a given query.
    """
    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        t_doc: float,
        min_delta_threshold: float,
        device: torch.device,
        hard_gate: bool = DEFAULT_HARD_GATE,
        spacy: Language = None,
        strategy_name: str = DEFAULT_COMPRESS_STRATEGY,
        recall_min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
        recall_max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
        recall_min_keep: int = DEFAULT_RECALL_MIN_KEEP,
    ):
        """
        Initializes the compressor with a pre-loaded model and inference hyperparameters.

        Args:
            model (nn.Module): The pre-loaded TextProbNet model.
            tokenizer (AutoTokenizer): The pre-loaded tokenizer corresponding to the model.
            t_doc (float): The sigmoid probability threshold for the DocFirstInferenceStrategy.
            min_delta_threshold (float): The minimum delta used by the sentence selector.
            device (torch.device): The device to run inference on (e.g., torch.device("cuda:0")).
            hard_gate (bool): If True, disables DocFirst soft-gating rescue.
            strategy_name (str): Sentence selector name. Defaults to the finalized recall-adaptive path.
        """
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        
        self.inference_strategy = build_doc_first_strategy(
            strategy_name=strategy_name,
            t_doc=t_doc,
            min_delta_threshold=min_delta_threshold,
            hard_gate=hard_gate,
            recall_min_keep_ratio=recall_min_keep_ratio,
            recall_max_keep_ratio=recall_max_keep_ratio,
            recall_min_keep=recall_min_keep,
        )
        
        # Load spaCy for sentence splitting
        self.nlp = spacy
        print(f"QueryAwareCompressor initialized successfully (strategy={strategy_name}).")

    def compress(
        self,
        batch_data: List[Tuple[str, List[dict]]],
        infer_bs: int = 24,
    ) -> List[List[dict]]:
        """
        Compresses a batch of documents based on their relevance to corresponding questions.

        Args:
            batch_data (List[Tuple[str, List[dict]]]): A list of tuples, where each tuple
                contains a question (str) and a list of paragraph dictionaries (List[dict]) to compress.
                Each paragraph dict should contain at least 'text', 'score', and 'title' keys.
            infer_bs (int): Micro-batch size for model inference to manage VRAM.

        Returns:
            List[List[dict]]: A list of lists of compressed paragraph dictionaries. The outer list corresponds
                to the input batch, and each inner list contains the compressed versions of the
                original paragraph dictionaries with preserved metadata.
        """
        if not batch_data:
            return []

        if getattr(self.model, "model_variant", "legacy") == "amortized":
            final_compressed_data = [
                [None for _ in paragraphs]
                for _, paragraphs in batch_data
            ]
            inference_examples = []
            paragraph_metadata = []

            for batch_item_idx, (question, paragraphs) in enumerate(batch_data):
                for paragraph_idx, paragraph_data in enumerate(paragraphs):
                    paragraph_text = paragraph_data["text"]
                    doc = self.nlp(paragraph_text)
                    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

                    if not sentences:
                        final_compressed_data[batch_item_idx][paragraph_idx] = {
                            **paragraph_data,
                            "text": "",
                        }
                        continue

                    inference_examples.append(
                        {
                            "example_id": len(inference_examples),
                            "question": question,
                            "title": resolve_example_title(paragraph_data),
                            "full_context": paragraph_text,
                            "sentence_texts": sentences,
                            "sentence_count": len(sentences),
                            "labels": [0] * len(sentences),
                        }
                    )
                    paragraph_metadata.append((batch_item_idx, paragraph_idx, sentences, paragraph_data))

            if not inference_examples:
                return final_compressed_data

            student_batch = build_amortized_student_batch(
                batch_of_examples=inference_examples,
                tokenizer=self.tokenizer,
                max_length=MAX_LENGTH,
            )

            chunk_logits_batches = []
            sentence_delta_batches = []
            sentence_valid_batches = []
            use_bfloat16 = self.device.type == "cuda"

            with torch.inference_mode():
                for i in tqdm(
                    range(0, student_batch["input_ids"].size(0), infer_bs),
                    desc="Inference",
                    leave=False,
                ):
                    ids = student_batch["input_ids"][i : i + infer_bs].to(self.device)
                    mask = student_batch["attention_mask"][i : i + infer_bs].to(self.device)
                    sentence_mask = student_batch["sentence_token_mask"][i : i + infer_bs].to(self.device)

                    with autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                        outputs = self.model(
                            input_ids=ids,
                            attention_mask=mask,
                            sentence_token_mask=sentence_mask,
                        )
                    chunk_logits_batches.append(outputs["chunk_logits"].cpu().float())
                    sentence_delta_batches.append(outputs["sentence_deltas"].cpu().float())
                    sentence_valid_batches.append(outputs["sentence_valid_mask"].cpu())

            chunk_logits = torch.cat(chunk_logits_batches, dim=0)
            sentence_deltas = torch.cat(sentence_delta_batches, dim=0)
            sentence_valid_mask = torch.cat(sentence_valid_batches, dim=0)

            for row_idx, (batch_item_idx, paragraph_idx, sentences, paragraph_data) in enumerate(paragraph_metadata):
                valid_sentence_indices = [
                    sent_idx
                    for sent_idx in range(len(sentences))
                    if sentence_valid_mask[row_idx, sent_idx].item()
                ]
                predicted_labels = ["no"] * len(sentences)
                if valid_sentence_indices:
                    dense_deltas = {
                        dense_idx: float(sentence_deltas[row_idx, original_idx].item())
                        for dense_idx, original_idx in enumerate(valid_sentence_indices)
                    }
                    dense_predictions = self.inference_strategy.predict_critical_sentences(
                        deltas=dense_deltas,
                        p0=float(chunk_logits[row_idx].item()),
                    )
                    for dense_idx, original_idx in enumerate(valid_sentence_indices):
                        if dense_idx < len(dense_predictions):
                            predicted_labels[original_idx] = dense_predictions[dense_idx]

                kept_sentence_indices = [
                    sent_idx
                    for sent_idx, label in enumerate(predicted_labels)
                    if label == "yes"
                ]
                final_compressed_data[batch_item_idx][paragraph_idx] = {
                    **paragraph_data,
                    "text": join_compressed_sentences(sentences, kept_sentence_indices),
                    "kept_sentence_indices": kept_sentence_indices,
                }

            return final_compressed_data

        final_compressed_data = [
            [None for _ in paragraphs]
            for _, paragraphs in batch_data
        ]
        all_texts_to_tokenize = []
        # Maps a flat index in all_texts_to_tokenize back to its origin.
        # Format: (batch_item_idx, paragraph_idx, context_type, original_sentences, original_paragraph_data)
        # context_type: 0 for full context (s0), or `sent_idx + 1` for context with a sentence removed.
        batch_map = []
        
        # print("Preparing batches for inference...")
        for batch_item_idx, (question, paragraphs) in enumerate(batch_data):
            for paragraph_idx, paragraph_data in enumerate(paragraphs):
                # Decompose paragraph into sentences
                paragraph_text = paragraph_data['text']
                title = resolve_example_title(paragraph_data)
                doc = self.nlp(paragraph_text)
                sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                n_sentences = len(sentences)

                if n_sentences == 0:
                    final_compressed_data[batch_item_idx][paragraph_idx] = {
                        **paragraph_data,
                        'text': "",
                    }
                    continue
                
                # Add the full context (for p0 and s0)
                all_texts_to_tokenize.append(
                    (question, build_title_context_text(title, paragraph_text, tokenizer=self.tokenizer)[0])
                )
                batch_map.append((batch_item_idx, paragraph_idx, 0, sentences, paragraph_data))

                # Add contexts with each sentence removed (for s_i)
                for sent_idx in range(n_sentences):
                    removed_sent = sentences[sent_idx]
                    ctx_minus_i = paragraph_text.replace(removed_sent, "").replace("  ", " ").strip()
                    context_for_score = ctx_minus_i if ctx_minus_i else paragraph_text
                    all_texts_to_tokenize.append(
                        (question, build_title_context_text(title, context_for_score, tokenizer=self.tokenizer)[0])
                    )
                    batch_map.append((batch_item_idx, paragraph_idx, sent_idx + 1, sentences, paragraph_data))

        if not all_texts_to_tokenize:
            return final_compressed_data

        # --- Perform Model Inference ---
        # print(f"Tokenizing and running inference on {len(all_texts_to_tokenize)} sequences...")
        tokenized_inputs = self.tokenizer(
            all_texts_to_tokenize,
            padding="longest", truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )
        
        all_scores = []
        use_bfloat16 = self.device.type == 'cuda'
        with torch.inference_mode():
            for i in tqdm(range(0, tokenized_inputs.input_ids.size(0), infer_bs), desc="Inference", leave=False):
                ids = tokenized_inputs["input_ids"][i : i + infer_bs].to(self.device)
                mask = tokenized_inputs["attention_mask"][i : i + infer_bs].to(self.device)
                
                with autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                    model_output = self.model(input_ids=ids, attention_mask=mask)
                    scores = model_output[0] if isinstance(model_output, (list, tuple)) else model_output
                all_scores.append(scores.cpu().float())
        
        batched_scores = torch.cat(all_scores, dim=0).reshape(-1).tolist()

        # --- Reconstruct scores and deltas for each paragraph ---
        scores_by_paragraph = {} # Key: (batch_item_idx, paragraph_idx), Value: {context_type: score}
        paragraph_metadata = {} # Key: (batch_item_idx, paragraph_idx), Value: (sentences, original_paragraph_data)
        
        for i, score in enumerate(batched_scores):
            batch_item_idx, paragraph_idx, context_type, sentences, original_paragraph_data = batch_map[i]
            key = (batch_item_idx, paragraph_idx)
            if key not in scores_by_paragraph:
                scores_by_paragraph[key] = {}
                paragraph_metadata[key] = (sentences, original_paragraph_data)
            scores_by_paragraph[key][context_type] = score

        # --- Apply compression strategy and compress in parallel ---
        def process_paragraph(args):
            key, paragraph_scores, sentences, original_paragraph_data = args
            batch_item_idx, paragraph_idx = key
            n_sentences = len(sentences)

            if not paragraph_scores or 0 not in paragraph_scores:
                # Error case - preserve original structure with empty text
                return batch_item_idx, paragraph_idx, {**original_paragraph_data, 'text': ""}

            p0 = paragraph_scores[0]
            deltas = {}
            for sent_idx in range(n_sentences):
                s_i = paragraph_scores.get(sent_idx + 1)
                if s_i is not None:
                    deltas[sent_idx] = p0 - s_i
            
            # Get 'yes'/'no' labels for each sentence
            predicted_labels = self.inference_strategy.predict_critical_sentences(deltas=deltas, p0=p0)
            
            # Concatenate 'yes' sentences
            kept_sentence_indices = [
                sent_idx
                for sent_idx, label in enumerate(predicted_labels)
                if label == "yes"
            ]
            compressed_text = join_compressed_sentences(sentences, kept_sentence_indices)
            
            # Create compressed paragraph with preserved metadata
            compressed_paragraph = {
                **original_paragraph_data,
                'text': compressed_text,
                'kept_sentence_indices': kept_sentence_indices,
            }
            
            return batch_item_idx, paragraph_idx, compressed_paragraph

        # Prepare arguments for parallel processing
        processing_args = []
        for key, paragraph_scores in scores_by_paragraph.items():
            sentences, original_paragraph_data = paragraph_metadata[key]
            processing_args.append((key, paragraph_scores, sentences, original_paragraph_data))

        # Process paragraphs in parallel
        from concurrent.futures import ThreadPoolExecutor
        import multiprocessing
        
        max_workers = min(8, multiprocessing.cpu_count())
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(process_paragraph, processing_args))
        
        # Organize results back into the correct structure
        for batch_item_idx, paragraph_idx, compressed_paragraph in results:
            final_compressed_data[batch_item_idx][paragraph_idx] = compressed_paragraph

        for batch_item_idx, (_, paragraphs) in enumerate(batch_data):
            for paragraph_idx, paragraph_data in enumerate(paragraphs):
                if final_compressed_data[batch_item_idx][paragraph_idx] is None:
                    final_compressed_data[batch_item_idx][paragraph_idx] = {
                        **paragraph_data,
                        'text': "",
                    }

        return final_compressed_data
