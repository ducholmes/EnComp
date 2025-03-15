import json
import re
import string
import argparse
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from google import genai
import backoff

import random
import numpy as np

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)


def extract_answer(text):
    if not text:  # Check if text is None or empty
        return ""
    # Using regex to find content between [answer] and [/answer] tags
    pattern = r"\[answer\](.*?)\[\/answer\]"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1)
    else:
        new_match = re.search(r"(?i)answer:\s*(.*)", text)
        if new_match:
            return new_match.group(1)
        else:
            final_match = re.search(r"(?i)answer is (.+)", text)
            return final_match.group(1) if final_match else text


def normalize_answer(s):
    """Lowercase, remove punctuation, articles, and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def f1_score(prediction, ground_truth):
    """Compute the F1 score between prediction and ground truth."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0, 0)

    if (
        normalized_prediction in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_ground_truth
    ):
        return ZERO_METRIC
    if (
        normalized_ground_truth in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_prediction
    ):
        return ZERO_METRIC

    accuracy = 1.0 if normalized_ground_truth in normalized_prediction else 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return (f1, precision, recall, accuracy)


def load_hotpotqa(dataset_path):
    """
    Loads data from a .jsonl file, extracting only contexts with isgold=True, and single answers.
    """
    standardized_data = []
    with open(dataset_path, "r") as f:
        for line in f:
            entry = json.loads(line)
            question = entry["question"]
            gold_contexts = [ctx["text"] for ctx in entry["ctxs"] if ctx["isgold"]]
            answer = entry["answers"][0] if entry["answers"] else ""
            standardized_data.append(
                {"question": question, "contexts": gold_contexts, "answer": answer}
            )
    return standardized_data


def load_2wikimultihopqa(dataset_path):
    with open(dataset_path, "r") as f:
        data = json.load(f)
    standardized_data = []
    for entry in data:
        question = entry["question"]
        contexts = [" ".join(paragraph[1]) for paragraph in entry["context"]]
        answer = entry["answer"]
        standardized_data.append(
            {"question": question, "contexts": contexts, "answer": answer}
        )
    return standardized_data


def load_musique(dataset_path):
    with open(dataset_path, "r") as f:
        data = json.load(f)
    standardized_data = []
    for entry in data:
        question = entry["question"]
        contexts = entry["contexts"]
        answer = entry["answer"]
        standardized_data.append(
            {"question": question, "contexts": contexts, "answer": answer}
        )
    return standardized_data


def load_data(dataset_path, dataset_type):
    if dataset_type == "hotpotqa":
        return load_hotpotqa(dataset_path)
    elif dataset_type == "2wiki":
        return load_2wikimultihopqa(dataset_path)
    elif dataset_type == "musique":
        return load_musique(dataset_path)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def generate_answer_huggingface(
    question, context, tokenizer, model, max_new_tokens=100
):
    # prompt = f"Question: {question}\n\nREFERENCE INFO: {context}\nEND REFERENCE.\n\nAnalyse and answer finally between [answer] [/answer] tags :"
    # prompt = f"Question: {question}\n\nREFERENCE INFO: {context}\nEND REFERENCE.\n\nBase on the reference, answer the Question without explanation:"
    prompt = f"Question: {question}\n\nCONTEXT: ```{context}```\n\n Answer:"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        temperature=0.2,
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return extract_answer(answer.strip())


# Define the retryable exception
RETRYABLE_EXCEPTIONS = (genai.errors.ServerError,)


@backoff.on_exception(
    backoff.expo,  # Exponential backoff
    RETRYABLE_EXCEPTIONS,  # Exceptions to trigger retry
    max_tries=10,  # Maximum number of attempts
    jitter=backoff.full_jitter,  # Add randomness to backoff
)
def generate_answer_flash(question, context, client):
    prompt = f"Question: {question}\n\nCONTEXT: ```{context}```\n\n Answer:"
    response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
    if response and response.text:
        return extract_answer(response.text.strip())
    else:
        return ""


def evaluate_model(model_type, model_name_or_api_key, dataset_path, dataset_type):
    data = load_data(dataset_path, dataset_type)

    if model_type == "huggingface":
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_api_key)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_api_key, torch_dtype=torch.float16
        ).to("cuda")
        generate_answer = lambda q, c: generate_answer_huggingface(
            q, c, tokenizer, model
        )
    elif model_type == "flash":
        client = genai.Client(api_key=model_name_or_api_key)
        generate_answer = lambda q, c: generate_answer_flash(q, c, client)
    else:
        raise ValueError("Unsupported model type. Choose 'huggingface' or 'flash'.")

    total_em = 0
    total_f1 = 0
    total_samples = len(data)

    for entry in tqdm(data, desc="Evaluating entries"):
        question = entry["question"]
        contexts = "\n".join(entry["contexts"])  # Concatenated gold documents
        reference_answer = entry["answer"]

        model_answer = generate_answer(question, contexts)

        em = exact_match_score(model_answer, reference_answer)
        f1, _, _, _ = f1_score(model_answer, reference_answer)

        total_em += em
        total_f1 += f1
        tqdm.write(f"Current total_f1: {total_f1:.4f}")

    average_em = total_em / total_samples
    average_f1 = total_f1 / total_samples
    print(f"Exact Match (EM): {average_em:.2%}")
    print(f"F1 Score: {average_f1:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLM on RAG task.")
    parser.add_argument(
        "--dataset", type=str, required=True, help="Path to the dataset file."
    )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=["hotpotqa", "2wiki", "musique"],
        help="Type of the dataset.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["huggingface", "flash"],
        help="Type of model to use.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Hugging Face model identifier or Flash API key.",
    )

    args = parser.parse_args()
    evaluate_model(args.model_type, args.model, args.dataset, args.type)
