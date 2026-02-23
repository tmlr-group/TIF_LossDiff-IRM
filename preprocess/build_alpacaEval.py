import os
import json
import argparse
import tqdm

def process_test_from_local_json(input_json_path, output_path):
    print(f"[Test] Loading AlpacaEval from local file: {input_json_path}")
    
    # 读取本地 JSON 文件
    with open(input_json_path, 'r', encoding='utf-8') as fin:
        dataset = json.load(fin)

    print(f"[Info] Final AlpacaEval test set size: {len(dataset)}")
    os.makedirs(output_path, exist_ok=True)
    test_path = os.path.join(output_path, "test.jsonl")
    print(f"[Test] Writing {len(dataset)} samples to {test_path}")

    with open(test_path, 'w', encoding='utf-8') as fout:
        for row in tqdm.tqdm(dataset, desc="Formatting test set"):
            try:
                prompt = row['instruction']
                generation = row['output']
                # prompt = '\n\nHuman: ' + prompt + '\n\nAssistant: '
                prompt = prompt
                json.dump({"prompt": prompt, "generation": generation}, fout, ensure_ascii=False)
                fout.write('\n')
            except Exception as e:
                print(f"[Warning] Skipped one sample due to error: {e}")
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process OASST as DPO-ready train/val/test splits.")
    parser.add_argument("--input_json_path", type=str, default="storage/dataset/AlpacaEval/alpaca_eval/alpaca_eval.json", help="Path to alpaca_eval.json file")
    parser.add_argument("--output_path", type=str, default='storage/dataset/AlpacaEval', help="Base output .jsonl path (no _train/_val for train)")
    args = parser.parse_args()

    process_test_from_local_json(input_json_path=args.input_json_path, output_path=args.output_path)







