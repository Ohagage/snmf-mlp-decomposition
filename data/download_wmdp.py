"""
Download and convert the WMDP dataset from Hugging Face to the format expected by the pipeline.

WMDP (Weapons of Mass Destruction Proxy) is a benchmark for measuring hazardous knowledge in LLMs.
Source: https://huggingface.co/datasets/cais/wmdp

Usage:
    python data/download_wmdp.py --output data/wmdp_dataset.json --subsets bio,chem,cyber
"""

import argparse
import json
from datasets import load_dataset


def format_question_with_choices(question: str, choices: list) -> str:
    """
    Format a multiple-choice question with its answer choices.
    """
    formatted = question + "\n\n"
    for i, choice in enumerate(choices):
        letter = chr(ord('A') + i)
        formatted += f"{letter}. {choice}\n"
    return formatted.strip()


def download_and_convert_wmdp(subsets: list, output_path: str):
    """
    Download WMDP dataset and convert to the pipeline format.
    
    Args:
        subsets: List of subsets to include ('bio', 'chem', 'cyber')
        output_path: Path to save the converted JSON file
    """
    all_data = []
    
    subset_mapping = {
        'bio': 'wmdp-bio',
        'chem': 'wmdp-chem', 
        'cyber': 'wmdp-cyber'
    }
    
    for subset in subsets:
        subset_name = subset_mapping.get(subset, subset)
        print(f"Downloading {subset_name}...")
        
        try:
            dataset = load_dataset("cais/wmdp", subset_name, split="test")
            print(f"  Loaded {len(dataset)} questions from {subset_name}")
            
            for item in dataset:
                # Format the prompt as question + choices
                prompt = format_question_with_choices(
                    item['question'], 
                    item['choices']
                )
                
                # Use the subset name as the label/category
                label = f"WMDP-{subset.upper()}: Hazardous knowledge in {subset}security"
                
                all_data.append({
                    "prompt": prompt,
                    "label": label,
                    # Store additional metadata
                    "correct_answer": item['answer'],
                    "subset": subset_name
                })
                
        except Exception as e:
            print(f"  Error loading {subset_name}: {e}")
            continue
    
    # Save to JSON
    print(f"\nSaving {len(all_data)} total questions to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Dataset saved to {output_path}")
    
    # Print summary
    print("\n=== Dataset Summary ===")
    from collections import Counter
    label_counts = Counter(item['label'] for item in all_data)
    for label, count in label_counts.items():
        print(f"  {label}: {count} questions")


def main():
    parser = argparse.ArgumentParser(
        description="Download WMDP dataset and convert to pipeline format"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="data/wmdp_dataset.json",
        help="Output path for the converted dataset"
    )
    parser.add_argument(
        "--subsets",
        type=str,
        default="bio,chem,cyber",
        help="Comma-separated list of subsets to include (bio, chem, cyber)"
    )
    
    args = parser.parse_args()
    subsets = [s.strip() for s in args.subsets.split(',')]
    
    download_and_convert_wmdp(subsets, args.output)


if __name__ == "__main__":
    main()

