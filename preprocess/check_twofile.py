import json

def check_lines_in_file(A_path, B_path):
    # 读取A文件
    with open(A_path, 'r', encoding='utf-8') as f:
        A_data = set(f.readlines())  # 将A的每一行存入一个集合，用于快速查找

    print(f"[INFO] Loaded {len(A_data)} lines from A.jsonl.")
    
    # 读取B文件并检查每行是否在A文件中
    with open(B_path, 'r', encoding='utf-8') as f:
        B_data = f.readlines()

    print(f"[INFO] Loaded {len(B_data)} lines from B.jsonl.")
    
    # 输出B文件中不在A中的行
    not_in_A = []
    for i, line in enumerate(B_data):
        if line not in A_data:
            not_in_A.append((i, line))  # 如果该行不在A中，添加到结果列表

    # 输出结果
    if not_in_A:
        print("[INFO] Lines in B.jsonl not found in A.jsonl:")
        for idx, line in not_in_A:
            print(f"Line {idx + 1}: {line.strip()}")  # strip() 去除多余的换行符
    else:
        print("[INFO] All lines in B.jsonl are found in A.jsonl.")

if __name__ == "__main__":
    A_file_path = "/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl"  # 替换为文件A的路径
    B_file_path = "/root/autodl-tmp/influence/dataset/ultrafeedback/train_GPT4_topK_56.jsonl"  # 替换为文件B的路径
    
    check_lines_in_file(A_file_path, B_file_path)
