#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch.nn import functional as F
from tqdm import tqdm
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="storage/dataset/ultrafeedback/train.jsonl")
    parser.add_argument("--output_file", type=str, default="storage/influence_eval/debug/Llama-3.1-8B/reward_margin/reward_margin.jsonl")
    parser.add_argument("--model_path", type=str, required=False, default="storage/dpo_ckpts/dpo-llama3.1-8b-noIns_ultra-lr2e-4", help="Policy model path (whose reward to compute)")
    parser.add_argument("--ref_model_path", type=str, required=False, default="storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged", help="Reference model path for DPO")
    parser.add_argument("--max_prompt_length", type=int, default=200)
    parser.add_argument("--max_completion_length", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--plot", action="store_true", help="Whether to plot histogram of reward margins")
    parser.add_argument("--use_lora", action="store_true", help="Whether the loaded model uses LoRA adapters")
    parser.add_argument("--save_seq_logp", action="store_true", help="Also save policy/ref chosen/rejected seq log-probs")
    return parser.parse_args()

def load_dpo_dataset(jsonl_path):
    dataset = load_dataset("json", data_files=jsonl_path, split="train")
    def is_valid(example):
        return all(k in example for k in ["prompt", "chosen", "rejected"]) and \
               isinstance(example["prompt"], str) and isinstance(example["chosen"], str) and isinstance(example["rejected"], str)
    return dataset.filter(is_valid)

@torch.no_grad()
def compute_reward_margins(policy_model, ref_model, tokenizer,
                           prompts, chosens, rejecteds,
                           max_prompt_len, max_completion_len, batch_size,
                           return_seq_logp=False):
    policy_model.eval()
    ref_model.eval()

    reward_margins = []
    payloads = []  # per-sample dicts for output

    for i in tqdm(range(0, len(prompts), batch_size)):
        batch_prompts = prompts[i:i+batch_size]
        batch_chosens = chosens[i:i+batch_size]
        batch_rejecteds = rejecteds[i:i+batch_size]
        actual_bs = len(batch_prompts)

        # duplicate prompts for chosen/rejected
        batch_all_prompts = batch_prompts + batch_prompts
        batch_all_completions = batch_chosens + batch_rejecteds

        # tokenize
        tokenizer.truncation_side = "left"
        prompt_tokens = tokenizer(batch_all_prompts, truncation=True, max_length=max_prompt_len, add_special_tokens=False)
        tokenizer.truncation_side = "right"
        completion_tokens = tokenizer(batch_all_completions, truncation=True, max_length=max_completion_len, add_special_tokens=False)

        # build inputs (prompt + completion), labels mask only on completion (to score completion likelihood)
        input_ids_list, attention_mask_list, labels_list = [], [], []
        for p_ids, c_ids in zip(prompt_tokens["input_ids"], completion_tokens["input_ids"]):
            input_ids = p_ids + c_ids
            attention_mask = [1] * len(input_ids)
            labels = [-100] * len(p_ids) + c_ids
            input_ids_list.append(torch.tensor(input_ids))
            attention_mask_list.append(torch.tensor(attention_mask))
            labels_list.append(torch.tensor(labels))

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id).to(policy_model.device)
        attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0).to(policy_model.device)
        labels = torch.nn.utils.rnn.pad_sequence(labels_list, batch_first=True, padding_value=-100).to(policy_model.device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            policy_logits = policy_model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
            ref_logits    = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]

        labels = labels[:, 1:].clone()
        loss_mask = labels != -100
        labels[labels == -100] = 0

        policy_log_probs = F.log_softmax(policy_logits.float(), dim=-1)
        ref_log_probs    = F.log_softmax(ref_logits.float(), dim=-1)

        policy_per_token_logp = torch.gather(policy_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)
        ref_per_token_logp    = torch.gather(ref_log_probs,    2, labels.unsqueeze(-1)).squeeze(-1)

        policy_seq_logps = (policy_per_token_logp * loss_mask).sum(dim=1)
        ref_seq_logps    = (ref_per_token_logp    * loss_mask).sum(dim=1)

        policy_chosen_logps   = policy_seq_logps[:actual_bs]
        policy_rejected_logps = policy_seq_logps[actual_bs:]
        ref_chosen_logps      = ref_seq_logps[:actual_bs]
        ref_rejected_logps    = ref_seq_logps[actual_bs:]

        reward_chosen = policy_chosen_logps - ref_chosen_logps
        reward_reject = policy_rejected_logps - ref_rejected_logps
        reward_margin = reward_chosen - reward_reject  # shape [bs]

        # collect
        for j in range(actual_bs):
            item = {
                "reward_chosen": float(reward_chosen[j].item()),
                "reward_rejected": float(reward_reject[j].item()),
                "reward_margin": float(reward_margin[j].item()),
            }
            if return_seq_logp:
                item.update({
                    "policy_chosen_logp":   float(policy_chosen_logps[j].item()),
                    "policy_rejected_logp": float(policy_rejected_logps[j].item()),
                    "ref_chosen_logp":      float(ref_chosen_logps[j].item()),
                    "ref_rejected_logp":    float(ref_rejected_logps[j].item()),
                })
            payloads.append(item)
            reward_margins.append(item["reward_margin"])

    return payloads, reward_margins

def main():
    args = parse_args()
    dataset = load_dpo_dataset(args.input_file)
    prompts  = [ex["prompt"]  for ex in dataset]
    chosens  = [ex["chosen"]  for ex in dataset]
    rejecteds= [ex["rejected"]for ex in dataset]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.use_lora:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()
        policy_model = PeftModel.from_pretrained(base, args.model_path, torch_dtype=torch.bfloat16)
        del base
        ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()
    else:
        policy_model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).cuda()
        ref_model    = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()

    print("[INFO] Computing reward margins...")
    payloads, margins = compute_reward_margins(policy_model, ref_model, tokenizer,
                                               prompts, chosens, rejecteds,
                                               args.max_prompt_length, args.max_completion_length, args.batch_size,
                                               return_seq_logp=args.save_seq_logp)

    print("[INFO] Saving reward margins...")
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for i, pld in enumerate(payloads):
            rec = {
                "prompt": prompts[i],
                "chosen": chosens[i],
                "rejected": rejecteds[i],
            }
            rec.update(pld)
            json.dump(rec, f, ensure_ascii=False)
            f.write("\n")

    if args.plot:
        import matplotlib.pyplot as plt
        base = os.path.splitext(args.output_file)[0]
        plt.figure(figsize=(8,5))
        plt.hist(margins, bins=300, alpha=0.7)
        plt.xlabel("Reward Margin")
        plt.ylabel("Frequency")
        plt.title("Distribution of Reward Margins")
        plt.tight_layout()
        out_png = base + "_reward_margin_hist.png"
        plt.savefig(out_png)
        print(f"[INFO] Saved histogram to {out_png}")

if __name__ == "__main__":
    main()
