#!/usr/bin/env python3
import json
import glob
import argparse
import sys
import os

def validate_json_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"ERROR: {filepath} does not contain a list at the root.")
            return None
        return data
    except Exception as e:
        print(f"ERROR: Failed to load {filepath}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Merge and validate JSON files containing lists.")
    parser.add_argument('inputs', nargs='+', help="Input JSON files or glob patterns (e.g. '*.json')")
    parser.add_argument('-o', '--output', default='merged.json', help="Output merged JSON file name")
    args = parser.parse_args()

    # Expand glob patterns
    input_files = []
    for pattern in args.inputs:
        expanded = glob.glob(pattern)
        if not expanded:
            print(f"WARNING: No files matched pattern {pattern}")
        input_files.extend(expanded)
    input_files = list(dict.fromkeys(input_files))  # Remove duplicates, preserve order

    if not input_files:
        print("No input files found. Exiting.")
        sys.exit(1)

    total_records = 0
    merged_data = []
    file_counts = {}

    for file in input_files:
        if not os.path.isfile(file):
            print(f"WARNING: {file} is not a file. Skipping.")
            continue
        data = validate_json_file(file)
        if data is None:
            print(f"Skipping {file} due to validation error.")
            continue
        count = len(data)
        file_counts[file] = count
        total_records += count
        merged_data.extend(data)
        print(f"{file}: {count} records")

    print("\nSummary:")
    for file, count in file_counts.items():
        print(f"{file}: {count} records")
    print(f"Total records (before merge): {total_records}")
    print(f"Total records (after merge): {len(merged_data)}")

    # Save merged data
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)
    print(f"Merged JSON saved as {args.output}")

if __name__ == "__main__":
    main()
