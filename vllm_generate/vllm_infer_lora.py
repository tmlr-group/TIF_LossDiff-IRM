import argparse
import json
import os
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest


# 1. 只新增一个 --lora_path 参数
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--lora_path",  type=str, default=None,
                        help="LoRA adapter dir")
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    return parser.parse_args()

# 其余函数 load_prompts / save_outputs 保持原样
def load_prompts(jsonl_path, tokenizer, max_length=256, truncation_mode='keep_end'):
    prompts = []
    flag = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            # data['prompt'] = data['prompt'].strip()[7:-10]      # debug
            if flag == 0:
                print(data['prompt'])
                flag = 1
            if "prompt" in data and isinstance(data["prompt"], str):
                tokenized = tokenizer.encode(data["prompt"])
                if len(tokenized) > max_length:
                    tokenized = tokenized[-max_length:] if truncation_mode == 'keep_end' else tokenized[:max_length]
                    truncated_prompt = tokenizer.decode(tokenized, skip_special_tokens=True)
                    prompts.append(truncated_prompt)
                else:
                    prompts.append(data["prompt"])
    return prompts

def save_outputs(prompts, generations, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for prompt, gen in zip(prompts, generations):
            json.dump({"prompt": prompt, "output": gen.outputs[0].text}, f, ensure_ascii=False)
            f.write("\n")

def run_inference(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path or args.model_path,
        trust_remote_code=True
    )

    llm = LLM(
        model=args.model_path,
        dtype=args.dtype,
        trust_remote_code=True,
        tokenizer=args.tokenizer_path or args.model_path,
        max_model_len=10240,
        # 2. 打开 LoRA 支持
        enable_lora=bool(args.lora_path),
        max_lora_rank=64,
        gpu_memory_utilization=0.95,
        tensor_parallel_size=args.tensor_parallel_size
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    prompts = load_prompts(args.input_path, tokenizer=tokenizer, max_length=256, truncation_mode='keep_end')
    print(f"[INFO] Loaded {len(prompts)} prompts.")

    all_outputs = []
    for i in tqdm(range(0, len(prompts), args.batch_size)):
        batch_prompts = prompts[i:i + args.batch_size]
        # 3. 如果传了 lora_path，就把它作为 lora_request
        if args.lora_path:
            lora_req = [LoRARequest("adapter", 1, args.lora_path)] * len(batch_prompts)
        else:
            lora_req = None
        if i == 0:
            print(lora_req)
        outputs = llm.generate(
            batch_prompts,
            sampling_params,
            lora_request=lora_req
        )
        all_outputs.extend(outputs)

    save_outputs(prompts, all_outputs, args.output_path)
    print(f"[INFO] Done. Saved to {args.output_path}")

if __name__ == "__main__":
    args = parse_args()
    run_inference(args)