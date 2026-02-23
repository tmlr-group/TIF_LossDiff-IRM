#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
from typing import List, Tuple, Any

def read_jsonl(path: str) -> List[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                # 跳过坏行
                continue
    return data

def try_get_float(d: dict, key: str):
    if key not in d:
        return None
    v = d[key]
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

def compute_slice_indices(n: int, keep_percent: float) -> Tuple[int, int]:
    """
    返回切片区间 [start, end) （end 为开区间），对应“中间 keep_percent%”。
    使用简单的 rank 近似：start=floor(n * (50%-K/2)/100), end=ceil(n * (50%+K/2)/100)
    """
    if n <= 0:
        return 0, 0
    lower_pct = (50.0 - keep_percent / 2.0) / 100.0
    upper_pct = (50.0 + keep_percent / 2.0) / 100.0
    start = int(math.floor(n * lower_pct))
    end = int(math.ceil(n * upper_pct))
    # 边界保护
    start = max(0, min(start, n))
    end = max(start, min(end, n))
    return start, end

def select_middle_percent(items: List[dict], key: str, keep_percent: float) -> List[dict]:
    # 仅保留 key 可解析为 float 的样本
    keyed = []
    for idx, d in enumerate(items):
        val = try_get_float(d, key)
        if val is not None and math.isfinite(val):
            keyed.append((val, idx))
    n = len(keyed)
    if n == 0:
        return []

    # 按 key 排序
    keyed.sort(key=lambda x: x[0])
    start, end = compute_slice_indices(n, keep_percent)

    # 取中间区间的原索引
    selected_idx = set(idx for _, idx in keyed[start:end])
    return [items[i] for i in range(len(items)) if i in selected_idx]

def write_jsonl(items: List[dict], path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in items:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="从 .jsonl 中按指定 key 选取中间 K% 的样本并输出 .jsonl"
    )
    parser.add_argument("--input", required=True, help="输入 .jsonl 路径")
    parser.add_argument("--key", required=True, help="用于排序筛选的字段名")
    parser.add_argument(
        "--keep_percent", type=float, required=True,
        help="保留的中间百分比 K（0 < K <= 100），例如 80"
    )
    parser.add_argument("--output", required=True, help="输出 .jsonl 路径")
    args = parser.parse_args()

    if not (0 < args.keep_percent <= 100):
        raise ValueError("keep_percent 必须满足 0 < K <= 100")

    items = read_jsonl(args.input)
    selected = select_middle_percent(items, args.key, args.keep_percent)
    write_jsonl(selected, args.output)

    total = len(items)
    kept = len(selected)
    print(f"总样本: {total}")
    print(f"保留样本: {kept}  （约 { (kept / total * 100) if total else 0:.2f}% ）")
    print(f"已写入: {args.output}")

if __name__ == "__main__":
    main()
