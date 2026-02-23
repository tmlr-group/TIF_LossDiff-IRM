#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from typing import List, Dict, Set, Any
import os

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
                continue
    return data

def normalize_text(s: str, modes: Set[str]) -> str:
    if "strip" in modes:
        s = s.strip()
    if "ws" in modes:
        s = " ".join(s.split())
    if "case" in modes:
        s = s.lower()
    return s

def build_key_set(items: List[dict], key: str, norm_modes: Set[str]) -> Set[str]:
    ks = set()
    for d in items:
        v = d.get(key, None)
        if isinstance(v, str):
            k = normalize_text(v, norm_modes)
            if k:
                ks.add(k)
    return ks

def safe_div(num: int, den: int) -> float:
    return (num / den) if den else 0.0

def main():
    ap = argparse.ArgumentParser(description="计算两个JSONL(按prompt等字段)的重叠指标，并保存到txt")
    ap.add_argument("--a", required=True, help="文件 A 路径")
    ap.add_argument("--b", required=True, help="文件 B 路径")
    ap.add_argument("--prompt_field", default="prompt", help="用于对齐的字段名（默认 prompt）")
    ap.add_argument(
        "--normalize",
        default="",
        help="规范化选项：case,strip,ws（小写、去首尾空白、折叠空格），例如 case,strip,ws"
    )
    ap.add_argument("--output", required=True, help="保存结果的txt文件路径")
    args = ap.parse_args()

    norm_modes = set()
    if args.normalize:
        for t in args.normalize.split(","):
            t = t.strip().lower()
            if t in {"case", "strip", "ws"}:
                norm_modes.add(t)

    data_a = read_jsonl(args.a)
    data_b = read_jsonl(args.b)

    keys_a = build_key_set(data_a, args.prompt_field, norm_modes)
    keys_b = build_key_set(data_b, args.prompt_field, norm_modes)

    inter = keys_a & keys_b
    union = keys_a | keys_b

    nA, nB = len(keys_a), len(keys_b)
    nI, nU = len(inter), len(union)

    jaccard = safe_div(nI, nU)
    overlap_coeff = safe_div(nI, min(nA, nB))
    precision_A_to_B = safe_div(nI, nA)
    recall_A_to_B = safe_div(nI, nB)
    f1 = safe_div(2 * precision_A_to_B * recall_A_to_B, (precision_A_to_B + recall_A_to_B)) if (precision_A_to_B + recall_A_to_B) > 0 else 0.0

    lines = []
    lines.append(f"=== Overlap Metrics (by field: {args.prompt_field}) ===")
    lines.append(f"|A|={nA}, |B|={nB}, |A∩B|={nI}, |A∪B|={nU}")
    lines.append(f"Jaccard(A,B)               = {jaccard:.6f}")
    lines.append(f"Overlap Coefficient        = {overlap_coeff:.6f}")
    lines.append(f"Precision(A→B)             = {precision_A_to_B:.6f}")
    lines.append(f"Recall(A→B)                = {recall_A_to_B:.6f}")
    lines.append(f"F1(A↔B)                    = {f1:.6f}")
    lines.append(f"Coverage_A_in_B (=|∩|/|A|) = {precision_A_to_B:.6f}")
    lines.append(f"Coverage_B_in_A (=|∩|/|B|) = {recall_A_to_B:.6f}")

    result_text = "\n".join(lines)

    # 打印
    print(result_text)

    # 保存
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(result_text + "\n")
    print(f"\n已保存结果到 {args.output}")

if __name__ == "__main__":
    main()
