import json
import argparse

def merge_jsonl_files(input_files, output_file):
    with open(output_file, 'w', encoding='utf-8') as fout:
        for file_path in input_files:
            print(f"[INFO] Processing {file_path}")
            with open(file_path, 'r', encoding='utf-8') as fin:
                for line in fin:
                    try:
                        data = json.loads(line.strip())
                        json.dump(data, fout, ensure_ascii=False)
                        fout.write('\n')
                    except json.JSONDecodeError:
                        print(f"[WARN] Skipping invalid JSON in {file_path}")
    print(f"[INFO] Merged {len(input_files)} files into {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge multiple .jsonl files into one.")
    parser.add_argument("--input_files", type=str, nargs='+', required=True,
                        help="List of .jsonl files to merge (space separated)")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Path to save the merged .jsonl file")
    args = parser.parse_args()

    merge_jsonl_files(args.input_files, args.output_file)
