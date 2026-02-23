import argparse
import json
import os
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def load_prompts(jsonl_path, tokenizer, max_length=256, truncation_mode='keep_end'):
    prompts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            # data['prompt'] = data['prompt'].strip()[7:-10]      # debug
            if "prompt" in data and isinstance(data["prompt"], str):
                tokenized = tokenizer.encode(data["prompt"])
                if len(tokenized) > max_length:
                    if truncation_mode == 'keep_start':
                        tokenized = tokenized[:max_length]
                    elif truncation_mode == 'keep_end':
                        tokenized = tokenized[-max_length:]
                    else:
                        raise ValueError("Invalid truncation mode. Use 'keep_start' or 'keep_end'.")
                    truncated_prompt = tokenizer.decode(tokenized, skip_special_tokens=True)
                    prompts.append(truncated_prompt)
                else:
                    prompts.append(data["prompt"])
    return prompts


def save_outputs(prompts, generations, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for prompt, gen in zip(prompts, generations):
            output = {
                "prompt": prompt,
                "output": gen.outputs[0].text
            }
            json.dump(output, f, ensure_ascii=False)
            f.write("\n")


def run_inference(args):
    print("[INFO] Loading model with vLLM...")
    llm = LLM(
        model=args.model_path,
        dtype=args.dtype,
        trust_remote_code=True,
        tokenizer=args.tokenizer_path or args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,  # Adjust as needed
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.model_path, trust_remote_code=True)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    print("[INFO] Loading prompts...")
    prompts = load_prompts(args.input_path, tokenizer=tokenizer, max_length=256, truncation_mode='keep_end')
    # prompts = prompts[:100]  # Limit to 100 prompts for testing
    print(f"[INFO] Loaded {len(prompts)} prompts.")

    all_outputs = []
    print("[INFO] Running batched inference...")
    for i in tqdm(range(0, len(prompts), args.batch_size)):
        batch_prompts = prompts[i: i + args.batch_size]
        outputs = llm.generate(batch_prompts, sampling_params)
        all_outputs.extend(outputs)

    print("[INFO] Saving outputs...")
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    save_outputs(prompts, all_outputs, args.output_path)
    print(f"[INFO] Inference completed. Results saved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/influence/dpo_ckpts/dpo_pythia410m_ultrafeedback_inf_thres0.0", help="Path to HF model directory")
    parser.add_argument("--tokenizer_path", type=str, default="/root/autodl-tmp/influence/dpo_ckpts/dpo_pythia410m_ultrafeedback_inf_thres0.0", help="Tokenizer path if different")
    parser.add_argument("--input_path", type=str, default="/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl", help="Path to input .jsonl with prompts")
    parser.add_argument("--output_path", type=str, default="/root/autodl-tmp/influence/model_generate/generate_by_dpo_pythia410m_ultra_inf_thre0.jsonl", help="Path to save generated .jsonl")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for inference")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size for model inference")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="float16, bfloat16, float32, or auto")

    args = parser.parse_args()
    run_inference(args)
