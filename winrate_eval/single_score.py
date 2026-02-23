import argparse
import json
import os
import time
import re
from dotenv import load_dotenv
from zhipuai import ZhipuAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

load_dotenv()

client = ZhipuAI(api_key=os.getenv("Zhipu_API_KEY"))
# client = ZhipuAI(api_key=api_key)


System_Template = """
Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please finally rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
"""

User_Template = """
[Question]
{prompt}

[The Start of Assistant's Answer]
{response}
[The End of Assistant's Answer]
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

def parse_rating(text):
    # 正则表达式，允许匹配小数（整数和小数都可以匹配）
    match = re.search(r"Rating:\s*\[\[([\d\.]+)\]\]", text)
    if not match:
        match = re.search(r"\[\[([\d\.]+)\]\]", text)
    if match:
        try:
            # 将匹配到的评分转为浮动数值
            return float(match.group(1))  # 这会同时支持整数和小数
        except ValueError:
            return None
    return None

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
    # policy_data = policy_data[:5]  # Limit to 100 samples for testing
    total_score = 0
    valid_count = 0
    invalid_count = 0

    futures = []
    index_mapping = {}
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        for i, item in enumerate(policy_data):
            prompt = item['prompt'].strip()
            response = item['output'].strip()

            user_text = User_Template.format(prompt=prompt, response=response)

            messages = [
                {"role": "system", "content": System_Template},
                {"role": "user", "content": user_text},
            ]

            future = executor.submit(submit_and_poll, messages, i)
            index_mapping[future] = (i, prompt, response)

        for future in tqdm(as_completed(index_mapping), total=len(index_mapping), desc="Evaluating"):
            i, prompt, response = index_mapping[future]
            content = future.result()

            if content is None:
                print(f"[Warning] Skipping index {i} due to API error.")
                continue

            score = parse_rating(content)
            if score is not None:
                total_score += score
                valid_count += 1
            else:
                invalid_count += 1
                print(f"[Warning] Invalid score format at index {i}:{content}")

            result_obj = {
                "prompt": prompt,
                "policy_response": response,
                "judge_output": content,
                "score": score,
            }
            write_jsonl_line(result_obj, args.output_path)

    avg_score = total_score / valid_count if valid_count > 0 else 0

    summary_lines = [
        "\n=== Evaluation Summary ===",
        f"Total examples            : {len(policy_data)}",
        f"Valid scores              : {valid_count}",
        f"Invalid scores            : {invalid_count}",
        f"Average valid score       : {avg_score:.2f}",
        f"Total evaluation time     : {time.time() - start_time:.2f} seconds"
    ]

    for line in summary_lines:
        print(line)

    summary_file = os.path.splitext(args.output_path)[0] + "_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        for line in summary_lines:
            f.write(line + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_file", type=str, default="xxx", help="Path to the JSONL file containing policy responses")
    parser.add_argument("--output_path", type=str, default="xxx", help="Path to save the evaluation results")
    parser.add_argument("--num_threads", type=int, default=10, help="Number of concurrent threads (default=10)")
    args = parser.parse_args()

    main(args)
