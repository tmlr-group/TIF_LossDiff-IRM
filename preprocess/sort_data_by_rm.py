import argparse
import json
import os
import matplotlib.pyplot as plt
from tqdm import tqdm


def load_loss_diff_data(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if "delta_dpo_loss" in ex and "reward_margin_train" in ex:
                data.append(ex)
    return data


def save_sorted_data(data, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for ex in data:
            json.dump(ex, f, ensure_ascii=False)
            f.write("\n")


def main(args):
    print(f"[INFO] Loading loss diff data from {args.input_path}")
    data = load_loss_diff_data(args.input_path)
    print(f"[INFO] Total samples loaded: {len(data)}")

    # 按 reward_margin_train 降序排序
    sorted_data = sorted(data, key=lambda x: x["reward_margin_train"], reverse=True)
    print(f"[INFO] Data sorted by reward_margin_train in descending order.")

    save_sorted_data(sorted_data, args.output_path)
    print(f"[INFO] Saved sorted data to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path", type=str,
        default="/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b/loss_diff/loss_diff.jsonl",
        help="Path to loss_diff.jsonl"
    )
    parser.add_argument(
        "--output_path", type=str,
        default="/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b/sorted_reward_margin.jsonl",
        help="Path to save sorted .jsonl"
    )
    args = parser.parse_args()

    main(args)
