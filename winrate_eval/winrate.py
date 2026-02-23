import argparse
import json
import os
import time
from dotenv import load_dotenv
from zhipuai import ZhipuAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

load_dotenv()
client = ZhipuAI(api_key=os.getenv("Zhipu_API_KEY"))


System_Template = """
Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie.
"""

User_Template = """[User Question]
{prompt}

[The Start of Assistant A's Answer]
{response_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{response_b}
[The End of Assistant B's Answer]
"""

def read_jsonl(file_name):
    data = []
    with open(file_name, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def write_jsonl_line(obj, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'a', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write('\n')

def parse_verdict(content):
    if "[[A]]" in content:
        return "loss"
    elif "[[B]]" in content:
        return "win"
    elif "[[C]]" in content:
        return "tie"
    else:
        return "invalid"

def submit_and_poll(messages, index, retry=3):
    for i in range(retry):
        try:
            task = client.chat.asyncCompletions.create(
                model="glm-4-plus",
                messages=messages,
                temperature=0.0,
                seed=index,
            )
            task_id = task.id
            task_status = ""

            while task_status not in ["SUCCESS", "FAILED"]:
                result = client.chat.asyncCompletions.retrieve_completion_result(id=task_id)
                task_status = result.task_status
                time.sleep(2)

            if task_status == "SUCCESS":
                return result.choices[0].message.content
            else:
                print(f"[Task Failed] task_id={task_id}, status={task_status}")
                return None

        except Exception as e:
            print(f"[Retry {i}] Exception on index {index}: {e}")
            time.sleep(i)
    return None

def main(args):
    start_time = time.time()

    policy_data = read_jsonl(args.policy_file)
    ref_data = read_jsonl(args.ref_file)
    assert len(policy_data) == len(ref_data), "Policy and reference data must have the same length"

    num_data = len(policy_data)
    win_count = tie_count = loss_count = invalid_count = 0

    futures = []
    index_mapping = {}
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        for i in range(num_data):
            prompt = policy_data[i]['prompt'].strip()
            policy_response = policy_data[i]['output'].strip()
            ref_response = ref_data[i]['output'].strip()

            user_text = User_Template.format(
                prompt=prompt,
                response_a=ref_response,
                response_b=policy_response
            )

            messages = [
                {"role": "system", "content": System_Template},
                {"role": "user", "content": user_text},
            ]

            future = executor.submit(submit_and_poll, messages, i)
            index_mapping[future] = (i, prompt, policy_response, ref_response)

        for future in tqdm(as_completed(index_mapping), total=num_data, desc="Evaluating"):
            i, prompt, policy_response, ref_response = index_mapping[future]
            content = future.result()

            if content is None:
                print(f"[Warning] Skipping index {i} due to API error.")
                continue

            verdict = parse_verdict(content)
            if verdict == "win":
                win_count += 1
            elif verdict == "loss":
                loss_count += 1
            elif verdict == "tie":
                tie_count += 1
            else:
                invalid_count += 1
                print(f"[Warning] Invalid verdict format at index {i}:\n{content}")

            result_obj = {
                "prompt": prompt,
                "policy_response": policy_response,
                "ref_response": ref_response,
                "judge_output": content,
                "verdict": verdict,
            }
            write_jsonl_line(result_obj, args.output_path)

    total = win_count + tie_count + loss_count
    winrate = (win_count + 0.5 * tie_count) / total if total > 0 else 0

    summary_lines = [
        "\n=== Evaluation Summary ===",
        f"Total examples           : {num_data}",
        f"Valid judgments          : {total}",
        f" - Policy wins           : {win_count} ({win_count / total * 100:.2f}%)",
        f" - Policy ties           : {tie_count} ({tie_count / total * 100:.2f}%)",
        f" - Policy losses         : {loss_count} ({loss_count / total * 100:.2f}%)",
        f"Invalid verdicts         : {invalid_count}",
        f"Final winrate (w + 0.5t) : {winrate:.4f}",
        f"Total evaluation time    : {time.time() - start_time:.2f} seconds"
    ]

    # 打印到终端
    for line in summary_lines:
        print(line)

    # 写入到日志文件
    summary_file = os.path.splitext(args.output_path)[0] + "_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        for line in summary_lines:
            f.write(line + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_file", type=str, default="xxx")
    parser.add_argument("--ref_file", type=str, default="xxx")
    parser.add_argument("--output_path", type=str, default="xxx")
    parser.add_argument("--num_threads", type=int, default=10, help="Number of concurrent threads (default=10)")
    args = parser.parse_args()

    main(args)
