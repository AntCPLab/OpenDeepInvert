import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Extract prompts from the validation split of a unified dataset.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task name, e.g. sst2, agnews, conll2003, alpaca, medalpaca, email, wiki."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Default: ./save/prompts/{task}_val_prompts.jsonl"
    )
    parser.add_argument(
        "--max_prompt_len",
        type=int,
        default=None,
        help="Optional max prompt length passed to load_unified_dataset."
    )
    args = parser.parse_args()

    from eia.data.glue import load_unified_dataset

    dataset = load_unified_dataset(args.task, max_prompt_len=args.max_prompt_len)

    if 'validation' not in dataset:
        raise ValueError(f"Dataset for task '{args.task}' has no 'validation' split.")

    val = dataset['validation']

    output_path = args.output or f'./save/prompts/{args.task}_val_prompts.jsonl'

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for i, sample in enumerate(val):
            prompt = sample.get('prompt', '')
            input_text = sample.get('input', '')
            record = {
                'index': i,
                'prompt': prompt,
            }
            if input_text:
                record['input'] = input_text
            if 'labels' in sample:
                record['labels'] = sample['labels']
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"Extracted {len(val)} prompts from '{args.task}' validation split to {output_path}")


if __name__ == "__main__":
    main()