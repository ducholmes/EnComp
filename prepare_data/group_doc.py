import json
import argparse
from collections import defaultdict

def merge_short_samples(samples):
    # First pass: Group samples by 'question'
    groups = defaultdict(list)
    for sample in samples:
        groups[sample['question']].append(sample)

    first_pass_samples = []

    for question, group in groups.items():
        long_samples = []
        short_samples = []
        for sample in group:
            if len(sample['sentences']) >= 4:
                long_samples.append(sample)
            else:
                short_samples.append(sample)

        # Keep all long samples as-is
        first_pass_samples.extend(long_samples)

        # Handle short samples
        if short_samples:
            # Calculate total sentences in short samples
            total_sentences = sum(len(s['sentences']) for s in short_samples)
            
            if total_sentences <= 16:
                # Merge all short samples into one
                merged_context = '\n'.join(s['full_context'] for s in short_samples)
                merged_sentences = []
                for s in short_samples:
                    merged_sentences.extend(s['sentences'])
                merged_sample = {
                    'question': question,
                    'full_context': merged_context,
                    'sentences': merged_sentences
                }
                first_pass_samples.append(merged_sample)
            else:
                # Split into 2 groups with equal number of short samples
                mid_point = len(short_samples) // 2
                group1 = short_samples[:mid_point]
                group2 = short_samples[mid_point:]
                
                # Create merged sample for group1
                if group1:
                    merged_context1 = '\n'.join(s['full_context'] for s in group1)
                    merged_sentences1 = []
                    for s in group1:
                        merged_sentences1.extend(s['sentences'])
                    merged_sample1 = {
                        'question': question,
                        'full_context': merged_context1,
                        'sentences': merged_sentences1
                    }
                    first_pass_samples.append(merged_sample1)
                
                # Create merged sample for group2
                if group2:
                    merged_context2 = '\n'.join(s['full_context'] for s in group2)
                    merged_sentences2 = []
                    for s in group2:
                        merged_sentences2.extend(s['sentences'])
                    merged_sample2 = {
                        'question': question,
                        'full_context': merged_context2,
                        'sentences': merged_sentences2
                    }
                    first_pass_samples.append(merged_sample2)
    
    # Second pass: Handle remaining short samples
    final_samples = []
    groups = defaultdict(list)
    
    # Re-group samples by question
    for sample in first_pass_samples:
        groups[sample['question']].append(sample)
    
    for question, group in groups.items():
        long_samples = []
        short_samples = []
        
        for sample in group:
            if len(sample['sentences']) >= 4:
                long_samples.append(sample)
            else:
                short_samples.append(sample)
        
        # Keep all long samples if no short samples
        if not short_samples:
            final_samples.extend(long_samples)
            continue
            
        # For each short sample, merge with the shortest long sample
        for short_sample in short_samples:
            if long_samples:
                # Find the shortest long sample
                shortest_long = min(long_samples, key=lambda x: len(x['sentences']))
                
                # Merge short sample into the shortest long sample
                shortest_long['full_context'] = shortest_long['full_context'] + '\n' + short_sample['full_context']
                shortest_long['sentences'].extend(short_sample['sentences'])
                
                # Remove the used long sample to prevent merging multiple short samples into the same long sample
                long_samples.remove(shortest_long)
                final_samples.append(shortest_long)
            else:
                # If no long samples exist, keep the short sample as-is
                final_samples.append(short_sample)
        
        # Add any remaining long samples
        final_samples.extend(long_samples)

    return final_samples

def parse_args():
    parser = argparse.ArgumentParser(description='Merge short samples in a JSON file.')
    parser.add_argument('--input', '-i', type=str, required=True, 
                        help='Path to the input JSON file')
    parser.add_argument('--output', '-o', type=str, required=True, 
                        help='Path to the output JSON file')
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Read input
    with open(args.input, 'r', encoding='utf-8') as f:
        samples = json.load(f)

    print(f'Before merge: {len(samples)} samples')

    merged_samples = merge_short_samples(samples)

    print(f'After merge: {len(merged_samples)} samples')

    # Write output
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(merged_samples, f, indent=2, ensure_ascii=False)
    
    print(f'Merged samples written to {args.output}')

if __name__ == "__main__":
    main()
