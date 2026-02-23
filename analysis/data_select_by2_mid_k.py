#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
from typing import List, Tuple, Dict, Any, Optional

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

def to_float(v: Any) -> Optional[float]:
    try:
        x = float(v)
        if math.isfinite(x):
            return x
        return None
    except (TypeError, ValueError):
        return None

def compute_slice_indices(n: int, keep_percent: float) -> Tuple[int, int]:
    """
    返回 [start, end) 区间，对应“中间 keep_percent%”。
    近似为：从 (50%-K/2) 分位到 (50%+K/2) 分位。
    """
    if n <= 0:
        return 0, 0
    lower_pct = (50.0 - keep_percent / 2.0) / 100.0
    upper_pct = (50.0 + keep_percent / 2.0) / 100.0
    start = int(math.floor(n * lower_pct))
    end = int(math.ceil(n * upper_pct))
    start = max(0, min(start, n))
    end = max(start, min(end, n))
    return start, end

def select_middle_percent(items: List[dict], key: str, keep_percent: float) -> List[dict]:
    """
    仅保留 key 可解析为 float 的样本；按 key 排序后取中间 K%。
    """
    keyed = []
    for i, d in enumerate(items):
        if key in d:
            val = to_float(d[key])
            if val is not None:
                keyed.append((val, i))
    if not keyed:
        return []
    keyed.sort(key=lambda x: x[0])
    start, end = compute_slice_indices(len(keyed), keep_percent)
    keep_idx = {idx for _, idx in keyed[start:end]}
    return [items[i] for i in range(len(items)) if i in keep_idx]

def write_jsonl(items: List[dict], path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in items:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

def build_prompt_map(items: List[dict], prompt_field: str) -> Dict[str, dict]:
    """
    将列表映射为 {prompt: item}；若 prompt 缺失或为空则跳过。
    若存在同 prompt 的多条，保留第一条（也可改成覆盖策略）。
    """
    mp = {}
    for d in items:
        p = d.get(prompt_field, None)
        if isinstance(p, str) and p.strip():
            if p not in mp:
                mp[p] = d
    return mp

def main():
    ap = argparse.ArgumentParser(description="两个JSONL按各自key取中间K%后，以prompt做交集并输出")
    ap.add_argument("--input_a", required=True, help="A 文件路径")
    ap.add_argument("--key_a", required=True, help="A 的排序字段")
    ap.add_argument("--input_b", required=True, help="B 文件路径")
    ap.add_argument("--key_b", required=True, help="B 的排序字段")
    ap.add_argument("--keep_percent", type=float, required=True, help="保留的中间百分比 K（0 < K <= 100）")
    ap.add_argument("--prompt_field", default="prompt", help="用于做交集的字段名（默认 prompt）")
    ap.add_argument("--output", required=True, help="输出 overlap.jsonl 路径")
    args = ap.parse_args()

    if not (0 < args.keep_percent <= 100):
        raise ValueError("keep_percent 必须满足 0 < K <= 100")

    data_a = read_jsonl(args.input_a)
    data_b = read_jsonl(args.input_b)

    sel_a = select_middle_percent(data_a, args.key_a, args.keep_percent)
    sel_b = select_middle_percent(data_b, args.key_b, args.keep_percent)

    map_a = build_prompt_map(sel_a, args.prompt_field)
    map_b = build_prompt_map(sel_b, args.prompt_field)

    # 求交集
    overlap_prompts = sorted(set(map_a.keys()) & set(map_b.keys()))

    # 以合并格式写出，保留双方完整对象，便于后续处理
    merged = []
    for p in overlap_prompts:
        merged.append({
            args.prompt_field: p,
            "a": map_a[p],
            "b": map_b[p]
        })

    write_jsonl(merged, args.output)

    total_a, total_b = len(data_a), len(data_b)
    kept_a, kept_b = len(sel_a), len(sel_b)
    overlap_n = len(merged)

    print(f"A 总样本: {total_a}，A 中间K%: {kept_a}")
    print(f"B 总样本: {total_b}，B 中间K%: {kept_b}")
    print(f"交集条数: {overlap_n}")
    if total_a > 0 and total_b > 0:
        print(f"占原始总样本比例: {overlap_n/(total_a):.2%}")
    if kept_a > 0 and kept_b > 0:
        print(f"占 A 中间K% 的比例: {overlap_n/kept_a:.2%}")
        print(f"占 B 中间K% 的比例: {overlap_n/kept_b:.2%}")

    print(f"已写入: {args.output}")

if __name__ == "__main__":
    main()
