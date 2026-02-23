import argparse
import yaml
import wandb
import datetime
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig

from accelerate import Accelerator, InitProcessGroupKwargs
from datetime import timedelta

# 或者直接用 torch.distributed
import torch.distributed as dist

# import os
# os.environ["NCCL_TIMEOUT"] = "3600"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume from checkpoint path.")
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_ultrachat_dataset(split_name, cache_dir=None):
    dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split=split_name, cache_dir=cache_dir)
    dataset = dataset.filter(lambda x: x.get("messages") is not None and len(x["messages"]) > 1)
    dataset = dataset.remove_columns([col for col in dataset.column_names if col != "messages"])
    print(f"[INFO] Loaded {len(dataset)} samples from split: {split_name}")
    return dataset

def train():
    args = parse_args()
    cfg = load_config(args.config)
    
    # accelerator = Accelerator()
    ipg = InitProcessGroupKwargs(timeout=timedelta(hours=2))  # 比如 2 小时
    accelerator = Accelerator(kwargs_handlers=[ipg])
    is_main_process = accelerator.is_main_process

    model_id = cfg["model_name_or_path"].split("/")[-1]
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    run_name = f"{model_id}-ultra200k-sft-bs{cfg['per_device_train_batch_size']}x{cfg.get('gradient_accumulation_steps', 1)}-lr{cfg['learning_rate']}-{timestamp}"

    if is_main_process:
        wandb.init(
            project=cfg["wandb_project"],
            config=cfg,
            name=run_name
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add chat template to support training from messages
    if tokenizer.chat_template is None:
        tokenizer.chat_template = """{% for message in messages %}
{{ '\n\nHuman: ' + message['content'] if message['role'] == 'user' else '\n\nAssistant: ' + message['content'] }}
{% endfor %}"""

    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"])
    
    # ===== LoRA support start =====
    peft_config = None
    if cfg.get("use_lora", False):
        if is_main_process:
            print("Using LoRA!!!!")
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        peft_config = LoraConfig(
            r=cfg.get("lora_r", 8),
            lora_alpha=cfg.get("lora_alpha", 16),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.get("target_modules", ["q_proj", "v_proj"]),
        )
        # 适配量化、冻结Embedding可选（可按需开启）
        # model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, peft_config)
        if is_main_process:
            print("[INFO] LoRA enabled with config:", peft_config)
    # ===== LoRA support end =====

    train_dataset = load_ultrachat_dataset("train_sft", cache_dir=cfg["data_cache_dir"])
    eval_dataset = load_ultrachat_dataset("test_sft", cache_dir=cfg["data_cache_dir"])

    # train_dataset = train_dataset.select(range(min(1000, len(train_dataset))))
    # eval_dataset = eval_dataset.select(range(min(1000, len(eval_dataset))))
    
    if is_main_process:
        print(f"Number of training data: {len(train_dataset)}")
        print(f"Number of eval data: {len(eval_dataset)}")
        print(tokenizer.apply_chat_template(train_dataset[0]["messages"], tokenize=False))

    # print("\n[DEBUG] First 3 samples from train_dataset:")
    # for i in range(3):
    #     print(train_dataset[i])

    # print("\n[DEBUG] First 3 samples from eval_dataset:")
    # for i in range(3):
    #     print(eval_dataset[i])
    
    # ===== 读取 FSDP 配置并传递给 SFTConfig =====
    sft_kwargs = {}
    if "fsdp" in cfg:
        sft_kwargs["fsdp"] = cfg["fsdp"]
    if "fsdp_config" in cfg:
        sft_kwargs["fsdp_config"] = cfg["fsdp_config"]

    training_args = SFTConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg.get("scheduler_type", "linear"),
        save_strategy=cfg.get('save_strategy', 'steps'),
        save_steps=cfg.get('save_steps', 2000),
        save_total_limit=cfg.get("save_total_limit", 1),
        logging_steps=cfg.get("logging_steps", 200),
        eval_strategy="steps",
        eval_steps=200,
        pad_token=tokenizer.pad_token,
        max_length=cfg.get("max_length", 512),
        report_to=cfg.get("report_to", "wandb"),
        bf16=cfg.get("bf16", False),
        fp16=cfg.get("fp16", False),
        remove_unused_columns=False,
        packing=False,
        disable_tqdm=False,
        **sft_kwargs   # 这里动态注入fsdp/fsdp_config
    )

    if is_main_process:
        print("++++++++++++++++++++++ Model ++++++++++++++++++++")
        print(model)
        print("++++++++++++++++++++++ Model ++++++++++++++++++++")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,  # 兼容 LoRA/非LoRA
    )
    
    # LoRA+FSDP 必须设置 auto_wrap_policy
    if peft_config is not None and getattr(trainer.accelerator.state, "fsdp_plugin", None):
        from peft.utils.other import fsdp_auto_wrap_policy
        fsdp_plugin = trainer.accelerator.state.fsdp_plugin
        fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model)
        print("[INFO] FSDP auto_wrap_policy set for PEFT/LoRA!")

    checkpoint = None
    if getattr(training_args, "resume_from_checkpoint", None) is not None:
        checkpoint = training_args.resume_from_checkpoint
    trainer.train(resume_from_checkpoint=checkpoint)
    
    if getattr(trainer, "is_fsdp_enabled", False):
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(cfg["output_dir"])
    if is_main_process:
        print("[INFO] Model saved to", cfg["output_dir"])

if __name__ == "__main__":
    train()