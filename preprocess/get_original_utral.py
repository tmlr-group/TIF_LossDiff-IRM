import os
import json
import random
import argparse
import datasets
import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split


def process(output_path, cache_dir, seed=0):
    print(f"[Train] Loading Ultrafeedback train_prefs...")
    dataset = datasets.load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", cache_dir=cache_dir)
    total_size = len(dataset)
    print(f"[Info] Total samples: {total_size}")
    output_path = os.path.join(output_path, 'original_train.jsonl')
    with open(output_path, 'w', encoding='utf-8') as fout:
        for row in tqdm.tqdm(dataset, desc="Formatting test set"):
            try:
                prompt = '\n\nHuman: ' + row['prompt'] + '\n\nAssistant: '
                chosen = row['chosen'][-1]['content']
                rejected = row['rejected'][-1]['content']
                json.dump({"prompt": prompt, "chosen": chosen, "rejected": rejected}, fout, ensure_ascii=False)
                fout.write('\n')
            except:
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Ultrafeedback as DPO-ready train/val/test splits.")
    parser.add_argument("--output_path", type=str, default='/root/autodl-tmp/influence/dataset/ultrafeedback', help="Base output .jsonl path (no _train/_val for train)")
    parser.add_argument("--cache_dir", type=str, default="/root/autodl-tmp/.cache/root", help="HuggingFace cache dir")

    args = parser.parse_args()

    process(output_path=args.output_path, cache_dir=args.cache_dir)
