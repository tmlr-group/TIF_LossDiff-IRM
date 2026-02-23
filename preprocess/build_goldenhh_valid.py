import os
import json
import random
import argparse
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split

def extract_anthropic_prompt(prompt_and_response):
    """Extract the anthropic prompt from a prompt and response pair."""
    search_term = '\n\nAssistant: '
    search_term_idx = prompt_and_response.rfind(search_term)
    assert search_term_idx != -1, f"Prompt and response does not contain '{search_term}'"
    return prompt_and_response[:search_term_idx + len(search_term)]

def split_prompt_and_responses(ex):
    prompt = extract_anthropic_prompt(ex['chosen'])
    chosen_response = ex['chosen'][len(prompt):]
    rejected_response = ex['rejected'][len(prompt):]
    return prompt, chosen_response, rejected_response


def process_train_val(output_base_path, cache_dir, valid_num=2000, seed=0):
    print(f"[Train] Loading GoldenHH train...")
    dataset = datasets.load_dataset("Unified-Language-Model-Alignment/Anthropic_HH_Golden", split="train", cache_dir=cache_dir)

    records = []
    for row in tqdm.tqdm(dataset, desc="Filtering + formatting"):
        try:
            prompt, chosen, rejected = split_prompt_and_responses(row)
            # prompt = prompt + " "
            records.append({
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected
            })
        except:
            continue

    df = pd.DataFrame(records)
    print(f"[Info] Total samples: {len(df)}")

    if valid_num >= len(df):
        raise ValueError(f"Requested valid_num={valid_num} >= total samples ({len(df)}), reduce valid_num.")

    train_df, val_df = train_test_split(
        df,
        test_size=valid_num,
        random_state=seed,
        shuffle=True,
    )

    print(f"[Info] Final train set size: {len(train_df)}")
    print(f"[Info] Final validation set size: {len(val_df)}")

    os.makedirs(output_base_path, exist_ok=True)
    train_path = os.path.join(output_base_path, "train.jsonl")
    val_path = os.path.join(output_base_path, "val.jsonl")

    print(f"[Train] Writing {len(train_df)} samples to {train_path}")
    train_df.to_json(train_path, orient="records", lines=True, force_ascii=False)

    print(f"[Val] Writing {len(val_df)} samples to {val_path}")
    val_df.to_json(val_path, orient="records", lines=True, force_ascii=False)

def process_test(output_path, cache_dir, seed=0):
    print(f"[Test] Loading GoldenHH test...")
    dataset = datasets.load_dataset("Unified-Language-Model-Alignment/Anthropic_HH_Golden", split="test", cache_dir=cache_dir)

    print(f"[Info] Final test set size: {len(dataset)}")
    os.makedirs(output_path, exist_ok=True)
    test_path = os.path.join(output_path, "test.jsonl")
    print(f"[Test] Writing {len(dataset)} samples to {test_path}")
    with open(test_path, 'w', encoding='utf-8') as fout:
        for row in tqdm.tqdm(dataset, desc="Formatting test set"):
            try:
                prompt, chosen, rejected = split_prompt_and_responses(row)
                # prompt = prompt + " "
                json.dump({"prompt": prompt, "chosen": chosen, "rejected": rejected}, fout, ensure_ascii=False)
                fout.write('\n')
            except:
                continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process GoldenHH as DPO-ready train/val/test splits.")
    parser.add_argument("--split", type=str, default='train', choices=["train", "test"], help="Which split to process")
    parser.add_argument("--output_path", type=str, default='/root/autodl-tmp/influence/dataset/goldenhh-10k', help="Base output .jsonl path")
    parser.add_argument("--cache_dir", type=str, default="/root/autodl-tmp/.cache/root", help="HuggingFace cache dir")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--valid_num", type=int, default=10000, help="Number of samples to use as validation set (only used for --split=train)")

    args = parser.parse_args()

    if args.split == "train":
        process_train_val(output_base_path=args.output_path, cache_dir=args.cache_dir, valid_num=args.valid_num, seed=args.seed)
    elif args.split == "test":
        process_test(output_path=args.output_path, cache_dir=args.cache_dir, seed=args.seed)
