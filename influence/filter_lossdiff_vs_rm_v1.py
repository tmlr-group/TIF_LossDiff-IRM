#!/usr/bin/env python3
# select_and_save_dropped.py  （可重命名）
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


def filter_middle_percent(data, key, drop_top_percent=0, drop_bottom_percent=0):
    sorted_data = sorted(data, key=lambda x: x[key])
    n = len(sorted_data)
    start = int(n * (drop_bottom_percent / 100))
    end = int(n * (1 - drop_top_percent / 100))
    selected = sorted_data[start:end]
    dropped   = sorted_data[:start] + sorted_data[end:]
    return selected, dropped


def save_jsonl(data, save_path, msg="Saved"):
    if not data:
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for ex in data:
            json.dump(ex, f, ensure_ascii=False)
            f.write("\n")
    print(f"[INFO] {msg} {len(data)} samples → {save_path}")


def plot_selection_scatter(all_data, selected_data, dropped_data, save_path):
    sel_ids   = {id(d) for d in selected_data}
    drop_ids  = {id(d) for d in dropped_data}

    plt.figure(figsize=(8, 6))
    # 背景全部被过滤的点
    plt.scatter(
        [d["delta_dpo_loss"] for d in all_data if id(d) in drop_ids],
        [d["reward_margin_train"] for d in all_data if id(d) in drop_ids],
        color="lightgray", alpha=0.4, s=6, label="Dropped"
    )
    # 被选中的点
    plt.scatter(
        [d["delta_dpo_loss"] for d in all_data if id(d) in sel_ids],
        [d["reward_margin_train"] for d in all_data if id(d) in sel_ids],
        color="red", alpha=0.6, s=6, label="Selected"
    )
    plt.xlabel("Delta DPO Loss (Train - Val)")
    plt.ylabel("Reward Margin (Train Model)")
    plt.title("Delta DPO Loss vs Reward Margin")
    plt.legend()
    plt.tight_layout()
    fig_path = save_path.replace(".jsonl", ".png")
    plt.savefig(fig_path, dpi=300)
    print(f"[INFO] Saved scatter plot → {fig_path}")
    plt.close()


def main(args):
    print(f"[INFO] Loading from {args.input_path}")
    data = load_loss_diff_data(args.input_path)
    print(f"[INFO] Total samples: {len(data)}")

    # 1) 按 delta_dpo_loss 过滤
    selected, dropped = filter_middle_percent(
        data,
        key="delta_dpo_loss",
        drop_top_percent=args.drop_top_delta_percent,
        drop_bottom_percent=args.drop_bottom_delta_percent,
    )
    print(f"[INFO] After delta filter → {len(selected)} kept, {len(dropped)} dropped")

    # 2) 按 reward_margin 再次过滤（仅在 selected 上做）
    if args.drop_top_reward_percent > 0 or args.drop_bottom_reward_percent > 0:
        selected, dropped2 = filter_middle_percent(
            selected,
            key="reward_margin_train",
            drop_top_percent=args.drop_top_reward_percent,
            drop_bottom_percent=args.drop_bottom_reward_percent,
        )
        dropped.extend(dropped2)
        print(f"[INFO] After reward filter → {len(selected)} kept, {len(dropped2)} extra dropped")

    # 3) 保存
    save_jsonl(selected, args.output_path, "Selected")
    if args.save_dropped_path:
        save_jsonl(dropped, args.save_dropped_path, "Dropped")

    # 4) 画图
    if args.plot:
        plot_selection_scatter(data, selected, dropped, args.output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save the SELECTED subset (.jsonl)")
    parser.add_argument("--save_dropped_path", type=str, default=None,
                        help="If given, also save the DROPPED samples here (.jsonl)")
    parser.add_argument("--drop_top_delta_percent", type=float, default=0)
    parser.add_argument("--drop_bottom_delta_percent", type=float, default=0)
    parser.add_argument("--drop_top_reward_percent", type=float, default=0)
    parser.add_argument("--drop_bottom_reward_percent", type=float, default=20)
    parser.add_argument("--plot", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    # 自动生成文件名（仅当 output_path 是目录时）
    print("output_path: ", args.output_path)
    if os.path.isdir(args.output_path):
        a = int(args.drop_top_delta_percent)
        b = int(args.drop_bottom_delta_percent)
        c = int(args.drop_top_reward_percent)
        d = int(args.drop_bottom_reward_percent)
        base_name = f"drop_lossdiff-top{a}-bottom{b}-reward_margin-top{c}-bottom{d}"
        args.output_path = os.path.join(args.output_path, f"{base_name}.jsonl")
        print(args.output_path)
        if args.save_dropped_path:
            if not args.save_dropped_path.lower().endswith(".jsonl"):
                # 当作目录：创建后自动拼文件名
                os.makedirs(args.save_dropped_path, exist_ok=True)
                args.save_dropped_path = os.path.join(
                    args.save_dropped_path, f"{base_name}_dropped.jsonl"
                )
            else:
                # 当作完整文件路径：只创建父目录
                os.makedirs(os.path.dirname(args.save_dropped_path), exist_ok=True)

    main(args)