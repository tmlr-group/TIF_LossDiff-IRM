import os
import json
import random
import argparse
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split

def process_train_val(rm_path, output_base_path, cache_dir, valid_ratio=0.2, seed=0, top_k_percent=None):
    print(f"[Train] Loading Ultrafeedback train_prefs...")
    dataset = datasets.load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", cache_dir=cache_dir)

    print(f"[RM] Loading reward model margins from {rm_path}")
    with open(rm_path, 'r', encoding='utf-8') as f:
        rm_data = [json.loads(line.strip()) for line in f]

    assert len(dataset) == len(rm_data), f"Mismatch in dataset ({len(dataset)}) and reward file ({len(rm_data)}) length!"

    records = []
    for row, rm_row in tqdm.tqdm(zip(dataset, rm_data), total=len(dataset), desc="Filtering + formatting"):
        score_chosen = row["score_chosen"]
        score_rejected = row["score_rejected"]
        margin = score_chosen - score_rejected
        rm_margin = rm_row['reward_margin']

        records.append({
            # "prompt": '\n\nHuman: ' + row['prompt'] + '\n\nAssistant: ',
            "prompt": row['prompt'],
            "chosen": row['chosen'][-1]['content'],
            "rejected": row['rejected'][-1]['content'],
            "margin": margin,
            "reward_margin": rm_margin
        })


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

    # 如果指定 top_k_percent，则从 train_df 中再挑选 top-K%
    if top_k_percent is not None:
        train_df = train_df.sort_values(by="reward_margin", ascending=False)
        top_k_count = int(len(train_df) * top_k_percent / 100)
        top_k_df = train_df.head(top_k_count)
        print(f"[TopK] Selected top {top_k_percent}% ({top_k_count}) samples by Openassistant1.4b reward margin.")

        topk_path = os.path.join(output_base_path, f"train_RM1.4b_topK_{int(top_k_percent)}.jsonl")
        top_k_df.drop(columns=["margin", "margin_bin"], errors="ignore").to_json(topk_path, orient="records", lines=True, force_ascii=False)
        print(f"[TopK] Saved top-{top_k_percent}% train set to {topk_path}")
    # ============ 新增：把 train/val 全量数据按照 reward_margin 降序排序并保存 ============
    train_df_sorted = train_df.sort_values(by="reward_margin", ascending=False)

    train_out_path = os.path.join(output_base_path, "train_curriRM1.4b.jsonl")

    train_df_sorted.drop(columns=["margin", "margin_bin"], errors="ignore").to_json(
        train_out_path, orient="records", lines=True, force_ascii=False
    )

    print(f"[Save] Train set saved to {train_out_path} (sorted by reward_margin)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Ultrafeedback as DPO-ready train/val/test splits.")
    parser.add_argument("--rm_path", type=str, default="storage/dataset/ultrafeedback/ultrabin_trainall_rm1.4b.jsonl", help="Path to reward_model.jsonl")
    parser.add_argument("--output_path", type=str, default='storage/dataset/ultrafeedback', help="Base output .jsonl path (no _train/_val for train)")
    parser.add_argument("--cache_dir", type=str, default="cache_dir", help="HuggingFace cache dir")
    parser.add_argument("--seed", type=int, default=0, help="Seed for test splitting")
    parser.add_argument("--top_k_percent", type=float, default=100, help="If set, select top-K% of train set by score margin")

    args = parser.parse_args()

    process_train_val(rm_path=args.rm_path, output_base_path=args.output_path, cache_dir=args.cache_dir, seed=args.seed, top_k_percent=args.top_k_percent)

