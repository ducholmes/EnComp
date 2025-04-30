import json
import re
import os
import argparse
from collections import defaultdict


def extract_fields(prompt_text):
    # Extract Question
    question_match = re.search(r"Question: `(.*?)`", prompt_text, re.DOTALL)
    question = question_match.group(1) if question_match else ""

    # Extract Full context
    context_match = re.search(r"Full context:```\n(.*?)\n```", prompt_text, re.DOTALL)
    full_context = context_match.group(1) if context_match else ""

    # Extract Sentence
    sentence_match = re.search(r"Sentence: `(.*?)`", prompt_text, re.DOTALL)
    sentence = sentence_match.group(1) if sentence_match else ""

    return question, full_context, sentence


def process_json_data(input_file, output_file):
    # Read the input JSON file
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Group by question and full context
    grouped_data = defaultdict(
        lambda: {"question": "", "full_context": "", "sentences": []}
    )

    for item in data:
        prompt = item.get("prompt", "")
        label = item.get("label", "")
        soft = item.get("soft", "")

        question, full_context, sentence = extract_fields(prompt)

        # Create a key for grouping
        key = f"{question}|{full_context}"

        # Add question and full_context if not already added
        if not grouped_data[key]["question"]:
            grouped_data[key]["question"] = question
            grouped_data[key]["full_context"] = full_context

        # Add sentence info
        sentence_info = {"sentence": sentence, "label": label, "soft": soft}
        grouped_data[key]["sentences"].append(sentence_info)

    # Convert defaultdict to list for JSON serialization
    result = list(grouped_data.values())

    # Write to output file
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Processing complete. Output saved to {output_file}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Process JSON data.")
    parser.add_argument("input_file", help="Path to the input JSON file")
    parser.add_argument("output_file", help="Path to the output JSON file")
    args = parser.parse_args()

    # Check if the input file exists
    if not os.path.exists(args.input_file):
        print(
            f"Input file {args.input_file} does not exist. Creating a sample file with the provided data."
        )

        # Create a sample file with the provided data
        sample_data = [
            {
                "prompt": 'Question: `What nationality was James Henry Miller\'s wife?`\nDon\'t answer this question yourself.\nFull context:```\nIncest: From a Journal of Love: The Unexpurgated Diary of Anaïs Nin (1932–1934) is a 1992 non-fiction book by Anaïs Nin. It is a continuation of the diary entries first published in "Henry and June: From the Unexpurgated Diary of Anaïs Nin". It features Nin\'s relationships with writer Henry Miller, his wife June Miller, the psychoanalyst Otto Rank, her father Joaquín Nin, and her husband Hugh Parker Guiler. She also copied some of her correspondence with these people into her diary. Much of this book was written in English, although those of her letters which were originally written in French and Spanish were translated. Most of this diary takes place in France, particularly Clichy, Paris and Louveciennes.\n```\nSentence: `Incest: From a Journal of Love: The Unexpurgated Diary of Anaïs Nin (1932–1934) is a 1992 non-fiction book by Anaïs Nin.`\nInstruction: Is this sentence from context supporting in answering the question? i.e. Is this piece (partially) critical to find the answer?\nAnswer simply "yes" or "no"\n',
                "label": "no",
                "soft": "no",
            },
            # Add more items from your sample
        ]

        with open(args.input_file, "w", encoding="utf-8") as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)

    # Process the data
    result = process_json_data(args.input_file, args.output_file)

    # Print the first group as an example
    if result:
        print("\nExample of first grouped record:")
        print(json.dumps(result[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
