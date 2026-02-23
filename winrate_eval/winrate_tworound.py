#!/usr/bin/env python3
# evaluate_winrate_qwen3_two_round.py
import argparse
import json
import os
import time
from math import sqrt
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
        return "A"
    if "[[B]]" in text:
        return "B"
    if "[[C]]" in text:
        return "C"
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
        max_model_len=args.max_model_len,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=2048,
        seed=args.seed,
    )

    # 3. 两轮评测
    rounds = [
        ("round1", "B"),  # policy 放 B 位
        ("round2", "A"),  # policy 放 A 位
    ]

    # 记录每轮 policy 胜/平/负
    stats = {r: {"win": 0, "tie": 0, "loss": 0, "invalid": 0} for r, _ in rounds}
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    for r_name, policy_pos in rounds:
        print(f"\n====== {r_name} (policy as {policy_pos}) ======")
        fout_path = os.path.splitext(args.output_path)[0] + f"_{r_name}.jsonl"
        with open(fout_path, "w", encoding="utf-8") as fout:
            for start_idx in tqdm(
                range(0, len(policy_data), args.batch_size),
                desc=f"Batches-{r_name}",
                total=(len(policy_data) + args.batch_size - 1) // args.batch_size,
            ):
                end_idx = min(start_idx + args.batch_size, len(policy_data))

                # 构造 prompts
                batch_prompts = []
                for i in range(start_idx, end_idx):
                    policy_resp = policy_data[i]["output"].strip()
                    ref_resp = ref_data[i]["output"].strip()
                    resp_a, resp_b = (ref_resp, policy_resp) if policy_pos == "B" else (policy_resp, ref_resp)
                    batch_prompts.append(
                        build_messages(
                            prompt=policy_data[i]["prompt"].strip(),
                            resp_a=resp_a,
                            resp_b=resp_b,
                            tokenizer=tokenizer,
                        )
                    )

                # 推理
                outputs = llm.generate(
                    batch_prompts, sampling_params=sampling, use_tqdm=False
                )

                # 解析
                for local_idx, out in enumerate(outputs):
                    global_idx = start_idx + local_idx
                    content = out.outputs[0].text
                    verdict = parse_verdict(content)

                    # 根据 policy 所在位置计算 policy 的胜负
                    if policy_pos == "B":
                        # verdict: A -> ref, B -> policy
                        if verdict == "B":
                            stats[r_name]["win"] += 1
                        elif verdict == "A":
                            stats[r_name]["loss"] += 1
                        elif verdict == "C":
                            stats[r_name]["tie"] += 1
                        else:
                            stats[r_name]["invalid"] += 1
                    else:  # policy_pos == "A"
                        # verdict: A -> policy, B -> ref
                        if verdict == "A":
                            stats[r_name]["win"] += 1
                        elif verdict == "B":
                            stats[r_name]["loss"] += 1
                        elif verdict == "C":
                            stats[r_name]["tie"] += 1
                        else:
                            stats[r_name]["invalid"] += 1

                    rec = {
                        "prompt": policy_data[global_idx]["prompt"],
                        "policy_response": policy_data[global_idx]["output"],
                        "ref_response": ref_data[global_idx]["output"],
                        "judge_output": content,
                        "verdict": verdict,
                        "round": r_name,
                        "policy_position": policy_pos,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 4. 汇总两轮
    def winrate(d):
        total = d["win"] + d["tie"] + d["loss"]
        return (d["win"] + 0.5 * d["tie"]) / total if total else 0.0

    wr1 = winrate(stats["round1"])
    wr2 = winrate(stats["round2"])
    final_wr = 0.5 * (wr1 + wr2)
    std_wr = sqrt(((wr1 - final_wr) ** 2 + (wr2 - final_wr) ** 2) / 2)

    summary_lines = [
        "\n====== Two-Round Evaluation Summary ======",
        f"Total examples                : {len(policy_data)}",
        f"Valid judgments round1        : {sum(stats['round1'][k] for k in ('win','tie','loss'))}",
        f"Valid judgments round2        : {sum(stats['round2'][k] for k in ('win','tie','loss'))}",
        f"Round1 winrate (policy as B)  : {wr1:.4f}",
        f"Round2 winrate (policy as A)  : {wr2:.4f}",
        f"Final winrate (avg)           : {final_wr:.4f}",
        f"Standard deviation (pos bias) : {std_wr:.4f}",
        f"Total evaluation time         : {time.time() - start:.2f} seconds",
    ]
    for line in summary_lines:
        print(line)
    with open(os.path.splitext(args.output_path)[0] + "_summary.txt", "w") as f:
        for line in summary_lines:
            f.write(line + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-round win-rate evaluation with local Qwen3-32B via vLLM")
    parser.add_argument("--policy_file", type=str, required=True,
                        help="jsonl with keys: prompt, output")
    parser.add_argument("--ref_file", type=str, required=True,
                        help="jsonl with keys: prompt, output")
    parser.add_argument("--output_path", type=str, required=True,
                        help="jsonl base name; per-round files will be _round1/2.jsonl")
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
                        help="random seed (unused when temperature=0)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="temperature")
    parser.add_argument("--max_model_len", type=int, default=10240,
                        help="max model length")
    args = parser.parse_args()
    main(args)