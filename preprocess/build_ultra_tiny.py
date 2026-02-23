import os
import json
import random
import argparse
import numpy as np
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

def process_train_val(
    output_base_path: str,
    cache_dir: str,
    n_train: int = 3000,
    n_val: int = 300,
    seed: int = 0,
):
    print(f"[Train] Loading Ultrafeedback train_prefs...")
    dataset = datasets.load_dataset(
        "HuggingFaceH4/ultrafeedback_binarized",
        split="train_prefs",
        cache_dir=cache_dir,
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
                    "margin": margin,
                })
        except Exception:
            continue

    df = pd.DataFrame(records)
    print(f"[Info] Total samples with margin >= 0: {len(df)}")

    need_total = n_train + n_val
    if len(df) < need_total:
        raise ValueError(f"Filtered dataset ({len(df)}) is smaller than requested total sample size ({need_total}).")

    # ---- 分箱：确保弱/强偏好都参与分层抽样 ----
    # 6 个区间： [0,0.5), [0.5,1.0), [1.0,1.5), [1.5,2.0), [2.0,2.5), [2.5, +inf)
    bins = [0.0, 0.49, 0.99, 1.49, 1.99, 2.49, 10.1]
    df["margin_bin"] = pd.cut(
        df["margin"],
        bins=bins,
        labels=False,
        include_lowest=True,
        right=False  # 左闭右开，更直观地把 0.5 放到第二个 bin
    )

    # 打印整体分布
    print("[Info] Bin edges:", bins)
    print("[Info] Overall bin distribution:")
    overall_counts = df["margin_bin"].value_counts().sort_index()
    print(overall_counts)

    # ---- 分层随机抽样，直接得到 train(3000) / val(300) ----
    y = df["margin_bin"].values
    idx = np.arange(len(df))

    sss = StratifiedShuffleSplit(
        n_splits=1,
        train_size=n_train,
        test_size=n_val,
        random_state=seed
    )

    train_index, val_index = next(sss.split(idx, y))
    train_df = df.iloc[train_index].copy()
    val_df = df.iloc[val_index].copy()

    # 再检查分布（应与总体分布近似等比例）
    print("[Info] Train bin distribution:")
    print(train_df["margin_bin"].value_counts().sort_index())
    print("[Info] Val bin distribution:")
    print(val_df["margin_bin"].value_counts().sort_index())

    # 丢弃辅助列
    for d in (train_df, val_df):
        d.drop(columns=["margin", "margin_bin"], errors="ignore", inplace=True)

    # 写文件
    os.makedirs(output_base_path, exist_ok=True)
    train_path = os.path.join(output_base_path, "train.jsonl")
    val_path = os.path.join(output_base_path, "val.jsonl")

    print(f"[Train] Writing {len(train_df)} samples to {train_path}")
    train_df.to_json(train_path, orient="records", lines=True, force_ascii=False)

    print(f"[Val] Writing {len(val_df)} samples to {val_path}")
    val_df.to_json(val_path, orient="records", lines=True, force_ascii=False)

def process_test(output_path, cache_dir, num_samples=300, seed=0):
    """
    从 Ultrafeedback 的 test_prefs 随机抽取 num_samples 条，写到 test.jsonl。
    会先做基本字段校验，确保 prompt / chosen / rejected 可用。
    """
    print(f"[Test] Loading Ultrafeedback test_prefs...")
    dataset = datasets.load_dataset(
        "HuggingFaceH4/ultrafeedback_binarized",
        split="test_prefs",
        cache_dir=cache_dir
    )

    # 过滤掉无效样本，避免写文件时报错
    def is_valid(row):
        try:
            return (
                isinstance(row.get("prompt", None), str) and
                isinstance(row["chosen"][-1]["content"], str) and
                isinstance(row["rejected"][-1]["content"], str)
            )
        except Exception:
            return False

    dataset = dataset.filter(is_valid)
    total_size = len(dataset)
    if total_size == 0:
        raise RuntimeError("[Test] No valid samples found in test_prefs after filtering.")

    k = min(num_samples, total_size)
    print(f"[Test] Total valid samples: {total_size}. Sampling {k} with seed={seed}.")

    # 可复现的随机采样
    rng = random.Random(seed)
    indices = list(range(total_size))
    rng.shuffle(indices)
    pick = indices[:k]
    sampled = dataset.select(pick)

    os.makedirs(output_path, exist_ok=True)
    test_path = os.path.join(output_path, "test.jsonl")
    print(f"[Test] Writing {len(sampled)} samples to {test_path}")

    with open(test_path, "w", encoding="utf-8") as fout:
        for row in tqdm.tqdm(sampled, desc="Formatting test set"):
            # 此处不再 try/continue，因为前面已经过滤过
            prompt = row["prompt"]
            chosen = row["chosen"][-1]["content"]
            rejected = row["rejected"][-1]["content"]
            json.dump(
                {"prompt": prompt, "chosen": chosen, "rejected": rejected},
                fout,
                ensure_ascii=False
            )
            fout.write("\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Ultrafeedback as DPO-ready train/val/test splits.")
    parser.add_argument("--split", type=str, default='train', choices=["train", "test"], help="Which split to process")
    parser.add_argument("--output_path", type=str, default='storage/dataset/ultrafeedback_5k3k', help="Base output dir for .jsonl files")
    parser.add_argument("--cache_dir", type=str, default="cache_dir", help="HuggingFace cache dir")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    parser.add_argument("--n_train", type=int, default=5000, help="Number of training samples to stratify-sample")
    parser.add_argument("--n_val", type=int, default=3000, help="Number of validation samples to stratify-sample")
    parser.add_argument("--n_test", type=int, default=300, help="Number of test samples to stratify-sample")
    args = parser.parse_args()

    if args.split == "train":
        process_train_val(
            output_base_path=args.output_path,
            cache_dir=args.cache_dir,
            n_train=args.n_train,
            n_val=args.n_val,
            seed=args.seed,
        )
    elif args.split == "test":
        process_test(
            output_path=args.output_path,
            cache_dir=args.cache_dir,
            num_samples=args.n_test,  # 测试集通常比验证集小
            seed=args.seed
        )
