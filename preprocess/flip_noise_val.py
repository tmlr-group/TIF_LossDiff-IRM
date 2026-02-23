import json
import random
import argparse

def add_noise(input_path, output_path, noise_rate, seed=0):
    """
    以一定概率翻转 chosen 和 rejected 字段
    """
    random.seed(seed)
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        for line in infile:
            data = json.loads(line.strip())
            if random.random() < noise_rate:
                # 翻转 chosen 和 rejected
                data['chosen'], data['rejected'] = data['rejected'], data['chosen']
            outfile.write(json.dumps(data, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add noise to JSONL dataset by flipping chosen/rejected.")
    parser.add_argument("--input", default="storage/dataset/ultrafeedback/val.jsonl", help="输入 .jsonl 文件路径")
    parser.add_argument("--output", default="storage/dataset/ultrafeedback/val_noise0.4.jsonl", help="输出 .jsonl 文件路径")
    parser.add_argument("--noise_rate", type=float, default=0.4, help="翻转概率，默认 0.2")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    
    args = parser.parse_args()
    add_noise(args.input, args.output, args.noise_rate)
    
