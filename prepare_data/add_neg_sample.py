import json
import random
import argparse
from copy import deepcopy
from collections import defaultdict

def augment_data(input_file, output_file, num_negative_samples=2):
    """
    Augment the dataset by adding negative samples for each question.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output JSON file
        num_negative_samples: Number of negative samples to add per question (default: 2)
    """
    
    # Load the data
    print("Loading data...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Group data by question
    print("Grouping data by question...")
    question_groups = defaultdict(list)
    for record in data:
        question_groups[record['question']].append(record)
    
    # Create mapping of question to all its full_contexts for quick lookup
    question_contexts = {}
    for question, records in question_groups.items():
        question_contexts[question] = set(record['full_context'] for record in records)
    
    # Get list of all questions for random sampling
    all_questions = list(question_groups.keys())
    
    print(f"Found {len(all_questions)} unique questions")
    print(f"Processing augmentation with {num_negative_samples} negative samples per question...")
    
    # Process each question
    augmented_data = []
    
    for current_question in all_questions:
        # Add all original records for this question
        original_records = question_groups[current_question]
        augmented_data.extend(original_records)
        
        # Get current question's contexts for similarity check
        current_contexts = question_contexts[current_question]
        
        # Get other questions to sample from
        other_questions = [q for q in all_questions if q != current_question]
        
        # Add negative samples
        negative_samples_added = 0
        max_attempts = 100  # Prevent infinite loops
        
        while negative_samples_added < num_negative_samples and max_attempts > 0:
            # Randomly pick a question to sample from
            source_question = random.choice(other_questions)
            source_records = question_groups[source_question]
            
            # Randomly pick a record from that question
            source_record = random.choice(source_records)
            
            # Check if this context is too similar (exact match)
            if source_record['full_context'] not in current_contexts:
                # Create negative sample
                negative_sample = deepcopy(source_record)
                negative_sample['question'] = current_question
                
                # Change all labels to "no" in sentences
                for sentence in negative_sample['sentences']:
                    sentence['label'] = 'no'
                    sentence['soft'] = 'no'
                    sentence['label_f'] = 'no'
                
                augmented_data.append(negative_sample)
                negative_samples_added += 1
                
                # Add to current contexts to avoid duplicates
                current_contexts.add(source_record['full_context'])
            
            max_attempts -= 1
        
        if negative_samples_added < num_negative_samples:
            print(f"Warning: Only found {negative_samples_added} unique negative samples for question: {current_question[:50]}...")
    
    # Save augmented data
    print(f"Saving augmented data to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(augmented_data, f, indent=2, ensure_ascii=False)
    
    print(f"Data augmentation complete!")
    print(f"Original records: {len(data)}")
    print(f"Augmented records: {len(augmented_data)}")
    print(f"Added negative samples: {len(augmented_data) - len(data)}")

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Augment dataset with negative samples')
    parser.add_argument('-i', '--input', required=True, help='Input JSON file path')
    parser.add_argument('-o', '--output', required=True, help='Output JSON file path')
    parser.add_argument('-n', '--num-negative', type=int, default=2, 
                       help='Number of negative samples per question (default: 2)')
    
    args = parser.parse_args()
    
    try:
        augment_data(args.input, args.output, num_negative_samples=args.num_negative)
    except FileNotFoundError:
        print(f"Error: Could not find input file '{args.input}'")
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in '{args.input}'")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()