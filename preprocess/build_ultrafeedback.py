import os
import json
import random
import argparse
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split

def process_train_val(output_base_path, cache_dir, valid_ratio=0.2, seed=0):
    print(f"[Train] Loading Ultrafeedback train_prefs...")
    dataset = datasets.load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", cache_dir=cache_dir)

    records = []
    for row in tqdm.tqdm(dataset, desc="Filtering + formatting"):
        try:
            score_chosen = row["score_chosen"]
            score_rejected = row["score_rejected"]
            margin = score_chosen - score_rejected

            if margin >= 0.0:
                records.append({
                    "prompt": row['prompt'],
                    "chosen": row['chosen'][-1]['content'],
                    "rejected": row['rejected'][-1]['content'],
                    "margin": margin
                })
        except:
            continue

    df = pd.DataFrame(records)
    print(f"[Info] Total samples with margin >= 0: {len(df)}")

    # Split data into strong and weak preference sets
    bins = [0.49, 0.99, 1.49, 1.99, 2.49, 10.1]    
    df_strong = df[df['margin'] >= 0.5].copy()
    df_weak = df[df['margin'] < 0.5].copy()
    print(f"[Info] Strong preference samples (>=0.5): {len(df_strong)}")
    print(f"[Info] Weak preference samples (<0.5): {len(df_weak)}")

    df_strong['margin_bin'] = pd.cut(df_strong['margin'], bins=bins, labels=False)

    print("[Info] Bin distribution before split:")
    print(df_strong['margin_bin'].value_counts().sort_index())

    # Adjust split ratio so that validation set is ~20% of full set
    expected_val_size = int(len(df) * valid_ratio)
    val_ratio_in_strong = expected_val_size / len(df_strong)
    val_ratio_in_strong = min(val_ratio_in_strong, 0.5)  # avoid over-splitting

    print(f"[Info] Target val set size: {expected_val_size}, translating to {val_ratio_in_strong:.2%} of strong set")

    train_strong, val_df = train_test_split(
        df_strong,
        test_size=val_ratio_in_strong,
        stratify=df_strong['margin_bin'],
        random_state=seed
    )

    train_df = pd.concat([train_strong, df_weak], ignore_index=True)

    print(f"[Info] Final train set size: {len(train_df)}")
    print(f"[Info] Final validation set size: {len(val_df)}")

    # Drop helper columns
    train_df.drop(columns=["margin", "margin_bin"], errors="ignore", inplace=True)
    val_df.drop(columns=["margin", "margin_bin"], errors="ignore", inplace=True)

    os.makedirs(output_base_path, exist_ok=True)
    train_path = os.path.join(output_base_path, "train.jsonl")
    val_path = os.path.join(output_base_path, "val.jsonl")

    print(f"[Train] Writing {len(train_df)} samples to {train_path}")
    train_df.to_json(train_path, orient="records", lines=True, force_ascii=False)

    print(f"[Val] Writing {len(val_df)} samples to {val_path}")
    val_df.to_json(val_path, orient="records", lines=True, force_ascii=False)

def process_test(output_path, cache_dir, seed=0):
    print(f"[Test] Loading Ultrafeedback test_prefs...")
    dataset = datasets.load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs", cache_dir=cache_dir)
    total_size = len(dataset)

    split_index_path = os.path.join(cache_dir, 'ultrafeedback_valid-test_split_indices.json')
    if os.path.exists(split_index_path):
        with open(split_index_path, 'r') as f:
            split_indices = json.load(f)
        test_indices = split_indices['test']
    else:
        indices = list(range(total_size))
        local_rng = random.Random(seed)
        local_rng.shuffle(indices)
        half = total_size // 2
        val_indices = indices[:half]
        test_indices = indices[half:]
        split_indices = {'valid': val_indices, 'test': test_indices}
        os.makedirs(cache_dir, exist_ok=True)
        with open(split_index_path, 'w') as f:
            json.dump(split_indices, f)

    dataset = dataset.select(test_indices)
    os.makedirs(output_path, exist_ok=True)
    test_path = os.path.join(output_path, "test.jsonl")
    print(f"[Test] Writing {len(dataset)} samples to {test_path}")
    with open(test_path, 'w', encoding='utf-8') as fout:
        for row in tqdm.tqdm(dataset, desc="Formatting test set"):
            try:
                prompt = row['prompt']
                chosen = row['chosen'][-1]['content']
                rejected = row['rejected'][-1]['content']
                json.dump({"prompt": prompt, "chosen": chosen, "rejected": rejected}, fout, ensure_ascii=False)
                fout.write('\n')
            except:
                continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Ultrafeedback as DPO-ready train/val/test splits.")
    parser.add_argument("--split", type=str, default='train', choices=["train", "test"], help="Which split to process")
    parser.add_argument("--output_path", type=str, default='storage/dataset/ultrafeedback', help="Base output .jsonl path (no _train/_val for train)")
    parser.add_argument("--cache_dir", type=str, default="cache_dir", help="HuggingFace cache dir")
    parser.add_argument("--seed", type=int, default=0, help="Seed for test splitting")

    args = parser.parse_args()

    if args.split == "train":
        process_train_val(output_base_path=args.output_path, cache_dir=args.cache_dir, seed=args.seed)
    elif args.split == "test":
        process_test(output_path=args.output_path, cache_dir=args.cache_dir, seed=args.seed)
