import os
import json
import random
import argparse
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split


def process_train_val(output_base_path, cache_dir, valid_ratio=0.2, seed=0, top_k_percent=None):
    print(f"[Train] Loading Ultrafeedback train_prefs...")
    dataset = datasets.load_dataset(
        "HuggingFaceH4/ultrafeedback_binarized",
        split="train_prefs",
        cache_dir=cache_dir
    )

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
        except Exception:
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

    print(f"[Info] Target val set size: {expected_val_size}, "
          f"translating to {val_ratio_in_strong:.2%} of strong set")

    train_strong, val_df = train_test_split(
        df_strong,
        test_size=val_ratio_in_strong,
        stratify=df_strong['margin_bin'],
        random_state=seed
    )

    train_df = pd.concat([train_strong, df_weak], ignore_index=True)

    # 按 margin 从大到小排序
    train_df = train_df.sort_values(by="margin", ascending=False).reset_index(drop=True)
    print("[Info] Training set has been sorted by margin (descending).")

    # 如果指定 top_k_percent，则从已排序的 train_df 中再挑选 top-K%
    if top_k_percent is not None:
        top_k_count = int(len(train_df) * top_k_percent / 100)
        top_k_df = train_df.head(top_k_count)
        print(f"[TopK] Selected top {top_k_percent}% ({top_k_count}) samples by score margin.")

        topk_path = os.path.join(
            output_base_path,
            f"train_GPT4_topK_{int(top_k_percent)}.jsonl"
        )
        top_k_df.drop(
            columns=["margin", "margin_bin"],
            errors="ignore"
        ).to_json(
            topk_path,
            orient="records",
            lines=True,
            force_ascii=False
        )
        print(f"[TopK] Saved top-{top_k_percent}% train set to {topk_path}")

    # 保存完整训练集（已排序）
    train_path = os.path.join(output_base_path, "train_curriGPT4.jsonl")
    train_df.drop(
        columns=["margin", "margin_bin"],
        errors="ignore"
    ).to_json(
        train_path,
        orient="records",
        lines=True,
        force_ascii=False
    )
    print(f"[Train] Saved full training set (sorted by margin) to {train_path}")

    # # 保存验证集
    # val_path = os.path.join(output_base_path, "val.jsonl")
    # val_df.drop(
    #     columns=["margin", "margin_bin"],
    #     errors="ignore"
    # ).to_json(
    #     val_path,
    #     orient="records",
    #     lines=True,
    #     force_ascii=False
    # )
    # print(f"[Val] Saved validation set to {val_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process Ultrafeedback as DPO-ready train/val/test splits."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default='storage/dataset/ultrafeedback',
        help="Base output .jsonl path (no _train/_val for train)"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="cache_dir",
        help="HuggingFace cache dir"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for test splitting"
    )
    parser.add_argument(
        "--top_k_percent",
        type=float,
        default=64,
        help="If set, select top-K% of train set by score margin"
    )

    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    process_train_val(
        output_base_path=args.output_path,
        cache_dir=args.cache_dir,
        seed=args.seed,
        top_k_percent=args.top_k_percent
    )