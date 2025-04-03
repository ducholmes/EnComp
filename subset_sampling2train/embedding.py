import json
import numpy as np
from sentence_transformers import SentenceTransformer
import argparse


def process_json_record(record, embedder):
    """Processes a single JSON record to generate the embedding."""
    record_id = record["_id"]

    # 1. Embed the question
    question_embedding = embedder.encode(record["question"])

    # 2. Embed the context information
    context_titles = [doc[0] for doc in record["context"]]
    level = record["level"]
    record_type = record["type"]
    merged_string = (
        "; ".join(context_titles) + f"; type: {record_type}; level: {level}."
    )
    context_embedding = embedder.encode(merged_string)

    # 3. Concatenate the embeddings
    combined_embedding = np.concatenate([question_embedding, context_embedding])

    return record_id, combined_embedding


def process_json_file(input_file, output_file):
    """Processes the input JSON file and saves the embeddings to a .npy file."""
    embedder = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")
    all_ids = []
    all_embeddings = []

    with open(input_file, "r") as f:
        try:
            data = json.load(f)
            if isinstance(data, list):
                for record in data:
                    try:
                        record_id, embedding = process_json_record(record, embedder)
                        all_ids.append(record_id)
                        all_embeddings.append(embedding)
                    except KeyError as e:
                        print(
                            f"Error: Missing key '{e}' in record: {record.get('_id', 'N/A')}"
                        )
                    except Exception as e:
                        print(
                            f"Error processing record: {e} for record ID: {record.get('_id', 'N/A')}"
                        )
            else:
                print("Error: Input file does not contain a JSON list.")
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

    output_dict = {"_id": all_ids, "embedding": np.array(all_embeddings)}
    np.save(output_file, output_dict)
    print(f"Processed {len(all_ids)} records and saved embeddings to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process a JSON file to generate embeddings."
    )
    parser.add_argument(
        "input_file",
        help="Path to the input JSON file (should contain a JSON list of records).",
    )
    parser.add_argument("output_file", help="Path to the output .npy file.")
    args = parser.parse_args()

    process_json_file(args.input_file, args.output_file)
