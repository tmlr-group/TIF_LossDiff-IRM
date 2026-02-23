"""
离线把 UltraChat-200k tokenize 成 arrow 文件。
运行：
python tokenize_ultrachat200k.py --model_name_or_path Qwen/Qwen2-7B-Instruct --cache_dir ./data
"""
import argparse, os
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--cache_dir", default="./data")
    p.add_argument("--max_length", type=int, default=2048)
    return p.parse_args()

def main():
    args = parse()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 如果 tokenizer 没有 template，再兜底
    if tokenizer.chat_template is None:
        tokenizer.chat_template = """{% for message in messages %}
{{ '\n\nHuman: ' + message['content'] if message['role'] == 'user' else '\n\nAssistant: ' + message['content'] }}
{% endfor %}"""

    def tokenize(batch):
        prompt = tokenizer.apply_chat_template(batch["messages"], tokenize=False)
        return tokenizer(
            prompt,
            truncation=True,
            max_length=args.max_length,
            return_tensors=None,
        )

    os.makedirs(args.cache_dir, exist_ok=True)
    for split in ["train_sft", "test_sft"]:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split)
        ds = ds.filter(lambda x: x.get("messages") and len(x["messages"]) > 1)
        ds = ds.remove_columns([c for c in ds.column_names if c != "messages"])
        ds = ds.map(tokenize, num_proc=os.cpu_count(), remove_columns=ds.column_names)
        ds.save_to_disk(os.path.join(args.cache_dir, f"ultrachat200k_{split}_tokenized"))
        print(f"Saved {len(ds)} samples for {split}")

if __name__ == "__main__":
    main()