import argparse
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch.nn import functional as F
from tqdm import tqdm
import math
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl")
    parser.add_argument("--output_file", type=str, default='/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-1epoch/loss_diff/loss_diff.jsonl')
    parser.add_argument("--train_model_path", type=str, default="/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-ultra-1epoch", help="Model trained on training set")
    parser.add_argument("--val_model_path", type=str, default="/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-valultra", help="Model trained on validation set")
    parser.add_argument("--ref_model_path", type=str, default="/root/autodl-tmp/sft_outputs/sft_pythia410m_ultra200k", help="Reference model path for DPO")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--max_prompt_length", type=int, default=200)
    parser.add_argument("--max_completion_length", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--plot", action="store_true", help="Whether to plot distribution and scatter")
    parser.add_argument("--use_lora", action="store_true", help="Whether the loaded model use LoRA")
    return parser.parse_args()

def load_dpo_dataset(jsonl_path):
    dataset = load_dataset("json", data_files=jsonl_path, split="train")

    def is_valid(example):
        return all(k in example for k in ["prompt", "chosen", "rejected"]) and \
               isinstance(example["prompt"], str) and isinstance(example["chosen"], str) and isinstance(example["rejected"], str)

    dataset = dataset.filter(is_valid)
    return dataset

@torch.no_grad()
def compute_dpo_loss(policy_model, ref_model, tokenizer, prompts, chosens, rejecteds, beta, max_prompt_len, max_completion_len, batch_size):
    policy_model.eval()
    ref_model.eval()
    slic_losses = []
    reward_margins = []

    for i in tqdm(range(0, len(prompts), batch_size)):
        batch_prompts = prompts[i:i+batch_size]
        batch_chosens = chosens[i:i+batch_size]
        batch_rejecteds = rejecteds[i:i+batch_size]
        actual_batch_size = len(batch_prompts)

        batch_all_prompts = batch_prompts + batch_prompts
        batch_all_completions = batch_chosens + batch_rejecteds

        tokenizer.truncation_side = "left"
        prompt_tokens = tokenizer(batch_all_prompts, truncation=True, max_length=max_prompt_len, add_special_tokens=False)
        tokenizer.truncation_side = "right"
        completion_tokens = tokenizer(batch_all_completions, truncation=True, max_length=max_completion_len, add_special_tokens=False)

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
            policy_outputs = policy_model(input_ids=input_ids, attention_mask=attention_mask)
            ref_outputs = ref_model(input_ids=input_ids, attention_mask=attention_mask)
            policy_logits = policy_outputs.logits[:, :-1, :]
            ref_logits = ref_outputs.logits[:, :-1, :]

        labels = labels[:, 1:].clone()
        loss_mask = labels != -100
        labels[labels == -100] = 0

        policy_log_probs = F.log_softmax(policy_logits.float(), dim=-1)
        ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)

        policy_per_token_logp = torch.gather(policy_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)
        ref_per_token_logp = torch.gather(ref_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)

        policy_seq_logps = (policy_per_token_logp * loss_mask).sum(dim=1)
        ref_seq_logps = (ref_per_token_logp * loss_mask).sum(dim=1)

        policy_chosen_logps = policy_seq_logps[:actual_batch_size]
        policy_rejected_logps = policy_seq_logps[actual_batch_size:]
        ref_chosen_logps = ref_seq_logps[:actual_batch_size]
        ref_rejected_logps = ref_seq_logps[actual_batch_size:]

        reward_chosen = policy_chosen_logps - ref_chosen_logps
        reward_rejected = policy_rejected_logps - ref_rejected_logps
        reward_margin = reward_chosen - reward_rejected

        slic_batch_loss = torch.relu(1 - beta * (reward_chosen - reward_rejected))

        slic_losses.extend(slic_batch_loss.tolist())
        reward_margins.extend(reward_margin.tolist())

    return slic_losses, reward_margins

def main():
    args = parse_args()
    dataset = load_dpo_dataset(args.input_file)
    prompts = [ex["prompt"] for ex in dataset]
    chosens = [ex["chosen"] for ex in dataset]
    rejecteds = [ex["rejected"] for ex in dataset]

    tokenizer = AutoTokenizer.from_pretrained(args.train_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.use_lora:
        from peft import PeftModel
        base_model_train = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()
        train_model = PeftModel.from_pretrained(base_model_train, args.train_model_path, torch_dtype=torch.bfloat16)
        del base_model_train
        base_model_val = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()
        val_model   = PeftModel.from_pretrained(base_model_val, args.val_model_path, torch_dtype=torch.bfloat16)
        del base_model_val
        
        ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()
        # print("train_model device:", next(train_model.parameters()).device)
        # print("val_model device:", next(val_model.parameters()).device)
        # print("train_model == val_model ?", train_model is val_model)
        # from peft import get_peft_model_state_dict
        # print("LoRA adapter trainable params:", len(get_peft_model_state_dict(train_model)))
        for n, p in val_model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                print(n, p.mean().item(), p.shape)
                break
        for n, p in train_model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                print(n, p.mean().item(), p.shape)
                break
    else:    
        train_model = AutoModelForCausalLM.from_pretrained(args.train_model_path, torch_dtype=torch.bfloat16).cuda()
        val_model = AutoModelForCausalLM.from_pretrained(args.val_model_path, torch_dtype=torch.bfloat16).cuda()
        ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model_path, torch_dtype=torch.bfloat16).cuda()

    print("[INFO] Computing DPO losses using train model...")
    train_dpo_losses, train_reward_margins = compute_dpo_loss(train_model, ref_model, tokenizer, prompts, chosens, rejecteds, args.beta, args.max_prompt_length, args.max_completion_length, args.batch_size)

    print("[INFO] Computing DPO losses using val model...")
    val_dpo_losses, _ = compute_dpo_loss(val_model, ref_model, tokenizer, prompts, chosens, rejecteds, args.beta, args.max_prompt_length, args.max_completion_length, args.batch_size)

    print("[INFO] Saving results...")
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    delta_dpo_losses = []
    with open(args.output_file, "w") as f:
        for i in range(len(prompts)):
            delta_dpo_loss = train_dpo_losses[i] - val_dpo_losses[i]
            delta_dpo_losses.append(delta_dpo_loss)
            json.dump({
                "prompt": prompts[i],
                "chosen": chosens[i],
                "rejected": rejecteds[i],
                "dpo_loss_train": train_dpo_losses[i],
                "dpo_loss_val": val_dpo_losses[i],
                "delta_dpo_loss": delta_dpo_loss,
                "reward_margin_train": train_reward_margins[i]
            }, f, ensure_ascii=False)
            f.write("\n")

    if args.plot:
        import matplotlib.pyplot as plt
        output_base = os.path.splitext(args.output_file)[0]  # 去掉 .jsonl 后缀
        plt.figure(figsize=(8, 5))
        plt.hist(delta_dpo_losses, bins=300, alpha=0.6)
        plt.xlabel("Delta DPO Loss (Train - Val)")
        plt.ylabel("Frequency")
        plt.title("Distribution of DPO Loss Differences")
        plt.tight_layout()
        plt.savefig(output_base + "_loss_diff_hist.png")
        print(f"[INFO] Saved histogram to {output_base}_loss_diff_hist.png")

        plt.figure(figsize=(8, 6))
        plt.scatter(delta_dpo_losses, train_reward_margins, alpha=0.4, s=8)
        plt.xlabel("Delta DPO Loss (Train - Val)")
        plt.ylabel("Reward Margin (Train Model)")
        plt.title("Reward Margin vs. Loss Difference")
        plt.tight_layout()
        plt.savefig(output_base + "_scatter.png")
        print(f"[INFO] Saved scatter plot to {output_base}_scatter.png")


if __name__ == "__main__":
    main()