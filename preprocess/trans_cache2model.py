import argparse
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

def main(args):
    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, case_dir=args.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        low_cpu_mem_usage=True
    )

    # 保存模型和 tokenizer 到 HuggingFace 格式
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="EleutherAI/pythia-2.8b", help="Path to the model or model name.")
    parser.add_argument("--cache_dir", type=str, default="/root/autodl-tmp/.cache/root", help="Where to store cached models.")
    parser.add_argument("--output_dir", type=str, default="/root/autodl-tmp/basemodels/pythia2.8b-base", help="Directory to save model and tokenizer.")

    args = parser.parse_args()
    main(args)
