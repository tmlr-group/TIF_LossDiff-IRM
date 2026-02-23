import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import argparse
import os
import json
import matplotlib.pyplot as plt
from trl import DPOTrainer, DPOConfig


def load_dpo_dataset(jsonl_path):
    dataset = load_dataset("json", data_files=jsonl_path, split="train")

    def is_valid(example):
        return all(k in example for k in ["prompt", "chosen", "rejected"]) and \
               isinstance(example["prompt"], str) and isinstance(example["chosen"], str) and isinstance(example["rejected"], str)

    dataset = dataset.filter(is_valid)
    dataset = dataset.remove_columns([col for col in dataset.column_names if col not in ["prompt", "chosen", "rejected"]])
    return dataset


def compute_sample_gradient_by_layer(trainer, example):
    trainer.model.eval()
    trainer.model.zero_grad()

    batch = trainer.tokenize_row(example, trainer.processing_class, trainer.max_prompt_length, trainer.max_completion_length, add_special_tokens=False)
    batch = trainer.data_collator([batch])
    batch = {k: v.to(trainer.model.device) for k, v in batch.items()}

    loss, _ = trainer.get_batch_loss_metrics(trainer.model, batch, train_eval="train")
    loss.backward()

    grad_dict = {}
    for name, param in trainer.model.named_parameters():
        if param.grad is not None:
            grad_dict[name] = param.grad.detach().cpu().clone()
    return grad_dict


def average_gradients_stream(dataset, trainer, cache_path):
    print("[INFO] Computing average validation gradient (stream mode)...")
    grad_sums = {}
    count = 0

    for example in tqdm(dataset):
        grad = compute_sample_gradient_by_layer(trainer, example)
        for name in grad:
            if name not in grad_sums:
                grad_sums[name] = grad[name].clone()
            else:
                grad_sums[name] += grad[name]
        count += 1
        torch.cuda.empty_cache()

    avg_grad = {name: grad_sums[name] / count for name in grad_sums}

    if cache_path:
        torch.save(avg_grad, cache_path)
        print(f"[INFO] Saved validation gradient to {cache_path}")

    return avg_grad


def dot_product_by_layer(grad1_dict, grad2_dict):
    dot_total = 0.0
    layer_influences = {}
    for name in grad1_dict:
        if name in grad2_dict:
            g1 = grad1_dict[name].view(-1)
            g2 = grad2_dict[name].view(-1)
            layer_dot = torch.dot(g1, g2).item()
            dot_total += layer_dot
            layer_influences[name] = layer_dot
    return dot_total, layer_influences


def analyze_influence(args):
    print("[INFO] Loading tokenizer and models...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = DPOConfig(
        output_dir="tmp/",
        per_device_train_batch_size=1,
        remove_unused_columns=False,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        max_length=args.max_length,
        report_to=[],
        beta=args.beta,
        loss_type=args.loss_type,
        truncation_mode=args.truncation_mode,
        disable_dropout=True,
        padding_value=tokenizer.pad_token_id,
        bf16=False,
    )

    print("[INFO] Loading datasets...")
    val_dataset = load_dpo_dataset(args.val_path)
    train_dataset = load_dpo_dataset(args.train_path)
    # val_dataset = val_dataset.select(range(min(10, len(val_dataset))))
    tmp_val_dataset = val_dataset.select(range(min(10, len(val_dataset))))
    # train_dataset = train_dataset.select(range(min(10, len(train_dataset))))
    print(f"[INFO] Loaded {len(train_dataset)} samples from train dataset.")
    print(f"[INFO] Loaded {len(val_dataset)} samples from val dataset.")

    trainer = DPOTrainer(
        model=args.model_path,
        ref_model=args.ref_model_path,
        processing_class=tokenizer,
        args=config,
        train_dataset=tmp_val_dataset,  # dummy dataset for init
    )

    val_grad_cache = os.path.join(os.path.dirname(args.output_path), "val_mean_grad.pt")
    mean_val_grad = average_gradients_stream(val_dataset, trainer, val_grad_cache)

    print("[INFO] Computing influence scores (stream mode)...")
    influences = []
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        for example in tqdm(train_dataset):
            grad = compute_sample_gradient_by_layer(trainer, example)
            influence, per_layer = dot_product_by_layer(grad, mean_val_grad)
            influences.append(influence)
            output = {
                "prompt": example["prompt"],
                "chosen": example["chosen"],
                "rejected": example["rejected"],
                "influence": influence,
                "layer_influence": per_layer,
            }
            json.dump(output, f, ensure_ascii=False)
            f.write("\n")
            torch.cuda.empty_cache()

    # 打印统计信息
    threshold = args.threshold
    above = sum(1 for v in influences if v > threshold)
    below = sum(1 for v in influences if v < threshold)
    total = len(influences)
    mean_influence = sum(influences) / total if total > 0 else 0

    print("\n[INFO] Influence Statistics:")
    print(f"Total samples: {total}")
    print(f"> {threshold}: {above} ({above / total:.2%})")
    print(f"< {threshold}: {below} ({below / total:.2%})")
    print(f"Mean influence: {mean_influence:.4f}")

    # 可视化
    if args.plot:
        plt.figure(figsize=(8, 5))
        plt.hist(influences, bins=300, alpha=0.4)
        plt.axvline(threshold, color='red', linestyle='--', label=f'Threshold = {threshold}')
        plt.title("Influence Score Distribution")
        plt.xlabel("Influence")
        plt.ylabel("Frequency")
        plt.legend()
        img_path = os.path.join(os.path.dirname(args.output_path), "influence.jpg")
        plt.savefig(img_path)
        print(f"[INFO] Influence distribution saved to {img_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/influence/dpo_ckpts/dpo_pythia1.4b_ultrafeedback", help="Path to trained DPO model")
    parser.add_argument("--ref_model_path", type=str, default="/root/autodl-tmp/sft_outputs/sft_pythia1.4b_ultra200k", help="Path to reference model")
    parser.add_argument("--val_path", type=str, default="/root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl", help="Validation set JSONL")
    parser.add_argument("--train_path", type=str, default="/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl", help="Training set JSONL")
    parser.add_argument("--output_path", type=str, default="/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-demo/influence.jsonl", help="Where to save influence scores")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss_type", type=str, default="sigmoid", help="Loss type used in DPO")
    parser.add_argument("--max_prompt_length", type=int, default=200)
    parser.add_argument("--max_completion_length", type=int, default=400)
    parser.add_argument("--max_length", type=int, default=600)
    parser.add_argument("--truncation_mode", type=str, default="keep_end")
    parser.add_argument("--threshold", type=float, default=0.0, help="Influence score threshold")
    parser.add_argument("--plot", action="store_true", help="Whether to plot the influence distribution")

    args = parser.parse_args()
    analyze_influence(args)
