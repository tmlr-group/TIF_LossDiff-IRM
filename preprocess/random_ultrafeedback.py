import argparse
import pandas as pd
import os

def extract_random_subset(input_path, output_path, percent, seed):
    # 读取原始数据
    print(f"[INFO] Loading data from {input_path} ...")
    df = pd.read_json(input_path, orient='records', lines=True)

    if percent <= 0 or percent > 100:
        raise ValueError("Percent must be in (0, 100].")

    # 抽样
    print(f"[INFO] Sampling {percent}% of the data with seed {seed} ...")
    sampled_df = df.sample(frac=percent / 100.0, random_state=seed)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 保存结果
    print(f"[INFO] Saving {len(sampled_df)} samples to {output_path}")
    sampled_df.to_json(output_path, orient='records', lines=True, force_ascii=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Randomly sample K percent from a train.jsonl file.")
    parser.add_argument("--input_path", type=str, default="storage/dataset/ultrafeedback/train.jsonl", help="Path to input train.jsonl file")
    parser.add_argument("--output_path", type=str, default="storage/dataset/ultrafeedback", help="Path to save the sampled output JSONL file")
    parser.add_argument("--percent", type=float, default=64, help="Percentage of data to sample, e.g. 10 for 10%")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()

    if os.path.isdir(args.output_path) or not args.output_path.endswith(".jsonl"):
        filename = f"train_random_{int(args.percent)}.jsonl"
        args.output_path = os.path.join(args.output_path, filename)

    extract_random_subset(args.input_path, args.output_path, args.percent, args.seed)
