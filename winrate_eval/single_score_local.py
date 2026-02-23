#!/usr/bin/env python3
# evaluate_single_score_qwen3.py
import argparse
import json
import os
import time
import re
from tqdm import tqdm

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ---------- 环境 ----------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

# ---------- Prompt 模板 ----------
SYS_PROMPT = """
Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please finally rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
"""

USER_TEMPLATE = """
[Question]
{prompt}

[The Start of Assistant's Answer]
{response}
[The End of Assistant's Answer]
"""

# ---------- 工具 ----------
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def parse_rating(text: str):
    """
    支持以下两种格式：
      Rating: [[7]]
      [[7]]
    也支持小数 [[7.5]]
    """
    m = re.search(r"(?i)rating:\s*\[\[([\d\.]+)\]\]", text)
    if not m:
        m = re.search(r"\[\[([\d\.]+)\]\]", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None

def build_messages(prompt, response, tokenizer):
    user = USER_TEMPLATE.format(prompt=prompt, response=response)
    msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": user},
    ]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

def main(args):
    start = time.time()

    # 1. 读数据
    policy_data = read_jsonl(args.policy_file)

    # 2. 初始化 tokenizer & vLLM
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, trust_remote_code=True
    )
    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        max_model_len=10240,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=2048,
        seed=args.seed,
    )

    # 3. 分批推理
    batch_size = args.batch_size
    total_score = valid_count = invalid_count = 0
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    with open(args.output_path, "w", encoding="utf-8") as fout:
        for start_idx in tqdm(
            range(0, len(policy_data), batch_size),
            desc="Batches",
            total=(len(policy_data) + batch_size - 1) // batch_size,
        ):
            end_idx = min(start_idx + batch_size, len(policy_data))

            # 构造 prompts
            batch_prompts = []
            for i in range(start_idx, end_idx):
                batch_prompts.append(
                    build_messages(
                        prompt=policy_data[i]["prompt"].strip(),
                        response=policy_data[i]["output"].strip(),
                        tokenizer=tokenizer,
                    )
                )

            # 推理
            outputs = llm.generate(batch_prompts, sampling_params=sampling, use_tqdm=False)

            # 解析并写盘
            for local_idx, out in enumerate(outputs):
                global_idx = start_idx + local_idx
                content = out.outputs[0].text
                score = parse_rating(content)

                if score is not None:
                    total_score += score
                    valid_count += 1
                else:
                    invalid_count += 1

                rec = {
                    "prompt": policy_data[global_idx]["prompt"],
                    "policy_response": policy_data[global_idx]["output"],
                    "judge_output": content,
                    "score": score,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 4. 统计
    avg_score = total_score / valid_count if valid_count else 0

    summary_lines = [
        "\n=== Evaluation Summary ===",
        f"Total examples          : {len(policy_data)}",
        f"Valid scores            : {valid_count}",
        f"Invalid scores          : {invalid_count}",
        f"Average valid score     : {avg_score:.2f}",
        f"Total evaluation time   : {time.time() - start:.2f} seconds",
    ]
    for line in summary_lines:
        print(line)

    with open(os.path.splitext(args.output_path)[0] + "_summary.txt", "w") as f:
        for line in summary_lines:
            f.write(line + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-score evaluation with local Qwen3-32B via vLLM")
    parser.add_argument("--policy_file", type=str, required=True,
                        help="jsonl with keys: prompt, output")
    parser.add_argument("--output_path", type=str, required=True,
                        help="jsonl to save per-sample judge results")
    parser.add_argument("--model_path", type=str,
                        default="../LLMs/Qwen3-32B",
                        help="local path of Qwen3-32B")
    parser.add_argument("--tokenizer_path", type=str,
                        default="../LLMs/Qwen3-32B",
                        help="local path of Qwen3-32B")
    parser.add_argument("--tensor_parallel_size", type=int, default=2,
                        help="tensor-parallel degree for vLLM")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="batch size to avoid OOM")
    parser.add_argument("--seed", type=int, default=47,
                        help="random seed")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="random seed")
    args = parser.parse_args()
    main(args)