from datasets import load_dataset
import json

def load_vicuna_benchmark(cache_dir):
    dataset = load_dataset("reciprocate/vicuna_benchmark_pairwise", split='train', cache_dir=cache_dir)

    out_dataset = []
    for row in dataset:
        # prompt = row['prompt'].replace("<|prompter|>", "\n\nHuman: ").replace("</s><|assistant|>", "\n\nAssistant: ")
        prompt = row['prompt'].replace("<|prompter|>", "").replace("</s><|assistant|>", "")
        chosen = row['selected']
        rejected = row['rejected']
        out_dataset.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
    return out_dataset

def save_vicuna_benchmark(data, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        for ex in data:
            json.dump(ex, f, ensure_ascii=False)
            f.write("\n")
    print(f"[INFO] Saved {len(data)} samples to {save_path}")

def main(args):
    dataset = load_vicuna_benchmark(args.cache_dir)
    print(f"[INFO] Loaded {len(dataset)} samples from Vicuna benchmark")
    save_vicuna_benchmark(dataset, args.output_path)
    print(f"[INFO] Saved dataset to {args.output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="cache_dir", help="Path to save filtered samples: .jsonl")
    parser.add_argument("--output_path", type=str, default="storage/dataset/vicuna_bench/test.jsonl", help="Path to save filtered samples: .jsonl")
    args = parser.parse_args()

    main(args)
