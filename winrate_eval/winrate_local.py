#!/usr/bin/env python3
# evaluate_winrate_qwen3.py
import argparse
import json
import os
import time
from tqdm import tqdm

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ---------- 环境 ----------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

# ---------- Prompt 模板 ----------
SYS_PROMPT = """
Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie.
"""

USER_TEMPLATE = """[User Question]
{prompt}

[The Start of Assistant A's Answer]
{response_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{response_b}
[The End of Assistant B's Answer]
"""

# ---------- 工具 ----------
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def parse_verdict(text: str):
    if "[[A]]" in text:
        return "loss"
    if "[[B]]" in text:
        return "win"
    if "[[C]]" in text:
        return "tie"
    return "invalid"

def build_messages(prompt, resp_a, resp_b, tokenizer):
    user = USER_TEMPLATE.format(prompt=prompt, response_a=resp_a, response_b=resp_b)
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
    ref_data = read_jsonl(args.ref_file)
    assert len(policy_data) == len(ref_data), "数据条数必须相同"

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
    )
    sampling = SamplingParams(
        temperature=0.0,   # 确定性
        max_tokens=2048,
        seed=args.seed,
    )

    # 3. 分批推理
    batch_size = args.batch_size
    win = tie = loss = invalid = 0
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    with open(args.output_path, "w", encoding="utf-8") as fout:
        for start_idx in tqdm(
            range(0, len(policy_data), batch_size),
            desc="Batches",
            total=(len(policy_data) + batch_size - 1) // batch_size,
        ):
            end_idx = min(start_idx + batch_size, len(policy_data))

            # 构造当前 batch 的 prompts
            batch_prompts = []
            for i in range(start_idx, end_idx):
                batch_prompts.append(
                    build_messages(
                        prompt=policy_data[i]["prompt"].strip(),
                        resp_a=ref_data[i]["output"].strip(),
                        resp_b=policy_data[i]["output"].strip(),
                        tokenizer=tokenizer,
                    )
                )

            # 推理
            outputs = llm.generate(batch_prompts, sampling_params=sampling, use_tqdm=False)

            # 解析并写盘
            for local_idx, out in enumerate(outputs):
                global_idx = start_idx + local_idx
                content = out.outputs[0].text
                verdict = parse_verdict(content)

                if verdict == "win":
                    win += 1
                elif verdict == "tie":
                    tie += 1
                elif verdict == "loss":
                    loss += 1
                else:
                    invalid += 1

                rec = {
                    "prompt": policy_data[global_idx]["prompt"],
                    "policy_response": policy_data[global_idx]["output"],
                    "ref_response": ref_data[global_idx]["output"],
                    "judge_output": content,
                    "verdict": verdict,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 4. 统计
    total = win + tie + loss
    winrate = (win + 0.5 * tie) / total if total else 0

    summary_lines = [
        "\n=== Evaluation Summary ===",
        f"Total examples           : {len(policy_data)}",
        f"Valid judgments          : {total}",
        f" - Policy wins           : {win} ({win/total*100:.2f}%)",
        f" - Policy ties           : {tie} ({tie/total*100:.2f}%)",
        f" - Policy losses         : {loss} ({loss/total*100:.2f}%)",
        f"Invalid verdicts         : {invalid}",
        f"Final winrate (w + 0.5t) : {winrate:.4f}",
        f"Total evaluation time    : {time.time() - start:.2f} seconds",
    ]
    for line in summary_lines:
        print(line)
    with open(os.path.splitext(args.output_path)[0] + "_summary.txt", "w") as f:
        for line in summary_lines:
            f.write(line + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Win-rate evaluation with local Qwen3-32B via vLLM")
    parser.add_argument("--policy_file", type=str, required=True,
                        help="jsonl with keys: prompt, output")
    parser.add_argument("--ref_file", type=str, required=True,
                        help="jsonl with keys: prompt, output")
    parser.add_argument("--output_path", type=str, required=True,
                        help="jsonl to save per-sample judge results")
    parser.add_argument("--model_path", type=str,
                        default="xxx",
                        help="local path of Qwen3-32B")
    parser.add_argument("--tokenizer_path", type=str,
                        default="xxx",
                        help="local path of Qwen3-32B")
    parser.add_argument("--tensor_parallel_size", type=int, default=2,
                        help="tensor-parallel degree for vLLM")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="batch size to avoid OOM")
    parser.add_argument("--seed", type=int, default=47,
                        help="random seed")
    args = parser.parse_args()
    main(args)