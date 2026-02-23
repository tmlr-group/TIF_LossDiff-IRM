import argparse
import yaml
import wandb
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from trl import DPOTrainer, DPOConfig
from torch.optim import AdamW
import datetime
from accelerate import Accelerator
from peft.utils.other import fsdp_auto_wrap_policy

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--train_file", type=str, required=True, help="Path to train data.")
    parser.add_argument("--output_dir", type=str, required=True, help="output_dir.")
    parser.add_argument("--run_name", type=str, required=True, help="output_dir.")
    parser.add_argument("--beta", type=float, required=True, help="beta")
    parser.add_argument("--learning_rate", type=float, required=True, help="beta")
    parser.add_argument("--num_train_epochs", type=int, required=True, help="epochs")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume from checkpoint path.")
    parser.add_argument("--do_shuffle", action="store_true", help="Whether to shuffle the training dataset.")
    args = parser.parse_args()
    return args


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_dpo_dataset(jsonl_path, do_shuffle=False, seed=42, model_type='Pythia'):
    dataset = load_dataset("json", data_files=jsonl_path, split="train")
    
    # For Llama-model, remove \n\nHuman and \n\nAssistant
    if model_type != 'Pythia':
        dataset = dataset.map(lambda x: {"prompt": x["prompt"].strip()[7:-10].strip()})
        print(dataset[0]['prompt'])
    
    def is_valid(example):
        return all(k in example for k in ["prompt", "chosen", "rejected"]) and \
               isinstance(example["prompt"], str) and isinstance(example["chosen"], str) and isinstance(example["rejected"], str)

    dataset = dataset.filter(is_valid)
    dataset = dataset.remove_columns([col for col in dataset.column_names if col not in ["prompt", "chosen", "rejected"]])

    if do_shuffle:
        print("[INFO] Shuffling training dataset")
        dataset = dataset.shuffle(seed=seed)
    return dataset


def compute_training_steps(cfg, train_dataset_len):
    per_device_batch = cfg["per_device_train_batch_size"]
    accum_steps = cfg.get("gradient_accumulation_steps", 1)
    num_epochs = cfg["num_train_epochs"]

    effective_batch_size = per_device_batch * accum_steps
    total_steps = (train_dataset_len // effective_batch_size) * num_epochs
    warmup_steps = int(cfg.get("warmup_ratio", 0.05) * total_steps)

    return total_steps, warmup_steps


def build_optimizer_and_scheduler(cfg, model, train_dataset_len):
    optimizer = AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0.01))
    total_steps, warmup_steps = compute_training_steps(cfg, train_dataset_len)
    scheduler = get_scheduler(
        name=cfg.get("scheduler_type", "linear"),
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def train():
    args = parse_args()
    cfg = load_config(args.config)
    cfg['train_file'] = args.train_file
    cfg['output_dir'] = args.output_dir
    cfg['run_name'] = args.run_name
    cfg['beta'] = args.beta
    cfg['num_train_epochs'] = args.num_train_epochs
    cfg['do_shuffle'] = args.do_shuffle
    cfg['learning_rate'] = args.learning_rate
    
    accelerator = Accelerator()
    is_main = accelerator.is_main_process

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    run_name = f"{cfg['run_name']}-bs{cfg['per_device_train_batch_size']}x{cfg.get('gradient_accumulation_steps', 1)}-lr{cfg['learning_rate']}-{timestamp}"

    if is_main:
        wandb.init(
            project=cfg["wandb_project"],
            config=cfg,
            name=run_name
        )

    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], low_cpu_mem_usage=True)
    if cfg.get("use_lora", False):
        ref_model = None
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(cfg.get("reference_model_path", cfg["model_name_or_path"]), low_cpu_mem_usage=True)
    # model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], cache_dir=cfg["cache_dir"], 
    #                                              low_cpu_mem_usage=True, torch_dtype=cfg.get('model_dtype', 'bfloat16'))
    # ref_model = AutoModelForCausalLM.from_pretrained(cfg.get("reference_model_path", cfg["model_name_or_path"]), cache_dir=cfg["cache_dir"], 
    #                                                  low_cpu_mem_usage=True, torch_dtype=cfg.get('model_dtype', 'bfloat16'))

    # 加载数据
    train_dataset = load_dpo_dataset(cfg["train_file"], do_shuffle=cfg.get("do_shuffle", False), seed=cfg.get("seed", 42), model_type=cfg.get('model_type', "Pythia"))
    eval_dataset = load_dpo_dataset(cfg["eval_file"], do_shuffle=False, model_type=cfg.get('model_type', "Pythia"))
    if is_main:
        print(f"[INFO] Loaded {len(train_dataset)} samples from train dataset.")
        print(f"[INFO] Loaded {len(eval_dataset)} samples from eval dataset.")

    # train_dataset = train_dataset.select(range(min(100, len(train_dataset))))
    # eval_dataset = eval_dataset.select(range(min(100, len(eval_dataset))))

    total_steps, warmup_steps = compute_training_steps(cfg, len(train_dataset))
    
    # 创建 DPOConfig 实例（替代 TrainingArguments）
    dpo_kwargs = {}
    training_args = DPOConfig(
        # 必选参数
        output_dir=cfg["output_dir"],
        logging_first_step=True,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        logging_steps=cfg.get("logging_steps", 10),
        save_strategy=cfg.get("save_strategy", "epoch"),
        save_steps=cfg.get("save_steps", 500),
        report_to=cfg.get("report_to", 'none'),
        bf16=cfg["bf16"],
        eval_strategy=cfg.get("eval_strategy", "steps"),
        eval_steps=cfg.get("eval_steps", 200),
        # DPO 参数
        beta=cfg.get("beta", 0.1),
        loss_type=cfg.get("loss_type", "sigmoid"),
        precompute_ref_log_probs=cfg.get("precompute_ref_log_probs", False),
        precompute_ref_batch_size=cfg.get("precompute_ref_batch_size", 16),

        # prompt / completion 长度设置
        max_length=cfg.get("max_length", 600),
        max_prompt_length=cfg.get("max_prompt_length", 200),
        max_completion_length=cfg.get("max_completion_length", 400),

        # 推荐开启：保持 label shape 一致
        remove_unused_columns=False,
        
        # optimizer and scheduler
        # learning_rate=cfg["learning_rate"],  # ✅ 控制学习率
        weight_decay=cfg.get("weight_decay", 0.01),  # ✅ 控制权重衰减
        warmup_steps=warmup_steps,  # ✅ 也可以直接传 steps
        lr_scheduler_type=cfg.get("lr_scheduler_type", "linear"), 

        # 可选高级参数（按需打开）
        disable_dropout=True,
        truncation_mode="keep_end",
        padding_value=tokenizer.pad_token_id,
        save_total_limit=cfg.get("save_total_limit", 4),
        **dpo_kwargs
    )

    # optimizer, scheduler = build_optimizer_and_scheduler(cfg, model, len(train_dataset))    

    peft_config = None
    if cfg.get("use_lora", False):
        from peft import LoraConfig, get_peft_model
        peft_config = LoraConfig(
            r=cfg.get("lora_r", 8),
            lora_alpha=cfg.get("lora_alpha", 16),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.get("target_modules", ["q_proj", "v_proj"]),
        )
        model = get_peft_model(model, peft_config)
        if is_main:
            print("[INFO] LoRA enabled:", peft_config)
        ref_model = None
    else:
        if is_main:
            print("[INFO] LoRA disabled, full-parameter training.")
    
    # 构建 DPOTrainer
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    # optimizers=(optimizer, scheduler),

    # # LoRA+FSDP 必须设置 auto_wrap_policy
    # if peft_config is not None and getattr(trainer.accelerator.state, "fsdp_plugin", None):
    #     from peft.utils.other import fsdp_auto_wrap_policy
    #     fsdp_plugin = trainer.accelerator.state.fsdp_plugin
    #     fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model)
    #     print("[INFO] FSDP auto_wrap_policy set for PEFT/LoRA!")

    checkpoint = None
    if getattr(training_args, "resume_from_checkpoint", None) is not None:
        checkpoint = training_args.resume_from_checkpoint
    trainer.train(resume_from_checkpoint=checkpoint)
    
    # if getattr(trainer, "is_fsdp_enabled", False):
    #     trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(cfg["output_dir"])
    if is_main:
        print("[INFO] Model saved to", cfg["output_dir"])

    # trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    # trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    train()
