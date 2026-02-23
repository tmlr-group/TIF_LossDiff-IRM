#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import warnings
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from typing import Optional, Union, Dict, Any
from dataclasses import dataclass, field

from trl import (
    DPOConfig,
    DPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE
from torch.utils.data import DataLoader, Dataset, IterableDataset, RandomSampler, SequentialSampler


from transformers.trainer_utils import has_length
from transformers.utils import logging
from transformers.integrations.tpu import tpu_spmd_dataloader




def safe_normalize(x, dim=-1, eps=1e-12):
    """Safely normalize vectors to avoid division by zero."""
    return x / (x.norm(dim=dim, keepdim=True) + eps)


logger = logging.get_logger(__name__)

@dataclass
class InfDPOConfig(DPOConfig):
    """Configuration for InfDPOTrainer with additional parameters for influence-based training."""
    
    # Influence-based training parameters
    alpha1: float = field(default=1.0, metadata={"help": "Weight for reward margin in sample selection"})
    alpha2: float = field(default=1.0, metadata={"help": "Weight for embedding similarity in sample selection"})
    selection_ratio: float = field(default=0.6, metadata={"help": "Ratio of samples to keep (middle X% of combined metrics)"})
    val_batch_size: int = field(default=32, metadata={"help": "Batch size for validation samples used in embedding similarity"})
    embedding_pooling: str = field(default="comp_mean", metadata={"help": "Pooling method for embeddings: comp_mean, comp_last, last_token, mean"})
    sep_text: str = field(default="", metadata={"help": "Separator between prompt and completion"})
    max_prompt_length: int = field(default=200, metadata={"help": "Maximum prompt length for embedding computation"})
    max_completion_length: int = field(default=400, metadata={"help": "Maximum completion length for embedding computation"})
    mval_ema_decay: float = field(default=0.9, metadata={"help": "EMA decay factor for global mVal update"})

    # ==== [NEW] alpha1/alpha2 线性调度参数（未设置则回退到固定 alpha） ====
    alpha1_start: Optional[float] = field(default=None, metadata={"help": "Linear schedule start value for alpha1"})
    alpha1_end: Optional[float] = field(default=None, metadata={"help": "Linear schedule end value for alpha1"})
    alpha2_start: Optional[float] = field(default=None, metadata={"help": "Linear schedule start value for alpha2"})
    alpha2_end: Optional[float] = field(default=None, metadata={"help": "Linear schedule end value for alpha2"})


@dataclass
class LocalArgs:
    train_file: str = field(default="")                 # 训练集 JSONL 路径（必填）
    eval_file: Optional[str] = field(default=None)      # 验证/测试 JSONL 路径（可为空）
    val_file: Optional[str] = field(default=None)       # 影响计算用的验证集 JSONL 路径（可为空）
    do_shuffle: bool = field(default=False)             # 是否打乱训练集


class InfDPOTrainer(DPOTrainer):
    """
    Influence-based DPO Trainer that selects training samples based on reward margin and embedding similarity.
    
    This trainer extends DPOTrainer by overriding concatenated_inputs and concatenated_forward methods
    to compute influence metrics and perform sample selection.
    """
    
    def __init__(self, *args, val_dataset=None, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Store separate validation dataset for influence computation
        self.val_dataset = val_dataset
        self._val_dataloader = None
        self._val_iter = None
        
        # Global mVal for EMA updates
        self._global_mval = None
        self._mval_initialized = False
        
        if self.val_dataset is not None:
            # 用父类的 _get_dataloader 构建，并且会走 accelerator.prepare
            self.val_dataset = self._prepare_dataset(self.val_dataset, self.processing_class, self.args, "val")
            self._val_dataloader = self._get_dataloader(
                dataset=self.val_dataset,
                description="InfluenceVal",
                batch_size=getattr(self.args, "val_batch_size", self.args.eval_batch_size),
                sampler_fn=self._get_eval_sampler,   # 顺序采样，确保确定性
                is_training=False,
            )
            self._val_iter = iter(self._val_dataloader)

    def _next_val_batch(self):
        if self._val_dataloader is None:
            return None
        try:
            batch = next(self._val_iter)
        except StopIteration:
            self._val_iter = iter(self._val_dataloader)
            batch = next(self._val_iter)
        # 放到设备、做 dtype/AMP 等适配
        return self._prepare_inputs(batch)
    
    def get_val_dataloader(self):
        """Return the internal validation dataloader used for influence computation.
        Built during __init__; provided here only for inspection/debugging.
        """
        return self._val_dataloader
    
    def get_batch_loss_metrics(
        self,
        model,
        batch: dict[str, Union[list, torch.LongTensor]],
        train_eval: str = "train",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        metrics = {}

        # 标准 DPO 前向（并可选返回嵌入，便于一次前向复用）
        model_output = self.concatenated_forward(model, batch, return_embeddings=True)

        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

        # 支持多 loss 组合（与 TRL 保持一致）
        losses, chosen_rewards, rejected_rewards = 0, 0, 0
        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"],
            model_output["rejected_logps"],
            ref_chosen_logps,
            ref_rejected_logps,
        )

        # 仅在训练阶段做影响选择，并且 val loader 存在
        if train_eval == "train" and self._val_dataloader is not None:
            val_batch = self._next_val_batch()
            if val_batch is not None:
                with torch.no_grad():
                    val_out = self.concatenated_forward(model, val_batch, return_embeddings=True)
                # mVal = mean(PC - PR) on val
                val_dirs = self._direction_from_embeddings(val_out["chosen_embeds"], val_out["rejected_embeds"])
                current_mval = safe_normalize(val_dirs.mean(dim=0), dim=-1)

                # EMA update for global mVal
                if not self._mval_initialized:
                    self._global_mval = current_mval.clone()
                    self._mval_initialized = True
                else:
                    ema_decay = getattr(self.args, "mval_ema_decay", 0.9)
                    self._global_mval = ema_decay * self._global_mval + (1 - ema_decay) * current_mval
                    self._global_mval = safe_normalize(self._global_mval, dim=-1)

                # 当前 train batch 的方向（已由同一次前向得到嵌入）
                train_dirs = self._direction_from_embeddings(
                    model_output.get("chosen_embeds"), model_output.get("rejected_embeds")
                )
                
                # 计算相似度分数
                sims = torch.matmul(train_dirs, self._global_mval.unsqueeze(-1)).squeeze(-1)
                
                # 计算 reward margin 分数
                reward_margins = chosen_rewards - rejected_rewards
                
                # 标准化分数到 [0, 1] 范围
                sims_norm = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)
                margins_norm = (reward_margins - reward_margins.min()) / (reward_margins.max() - reward_margins.min() + 1e-8)
                
                # ==== [NEW] 线性调度 alpha1/alpha2 ====
                alpha1_fixed = getattr(self.args, "alpha1", 1.0)
                alpha2_fixed = getattr(self.args, "alpha2", 1.0)
                a1s = getattr(self.args, "alpha1_start", None)
                a1e = getattr(self.args, "alpha1_end", None)
                a2s = getattr(self.args, "alpha2_start", None)
                a2e = getattr(self.args, "alpha2_end", None)

                progress = self._train_progress01()
                if a1s is not None and a1e is not None:
                    alpha1 = self._linear_schedule(a1s, a1e, progress)
                else:
                    alpha1 = alpha1_fixed
                if a2s is not None and a2e is not None:
                    alpha2 = self._linear_schedule(a2s, a2e, progress)
                else:
                    alpha2 = alpha2_fixed
                # ==== [NEW] END ====
                
                combined_scores = alpha1 * margins_norm + alpha2 * sims_norm

                # 取"中间百分之 K"的样本
                num_samples = combined_scores.shape[0]
                keep = max(1, int(num_samples * getattr(self.args, "selection_ratio", 0.6)))
                order = torch.argsort(combined_scores)
                start = (num_samples - keep) // 2
                keep_idx = order[start:start + keep]

                mask = torch.zeros_like(losses)
                mask[keep_idx] = 1.0
                losses = losses * mask

                # 记录影响选择指标
                metrics["influence/selection_ratio"] = (mask.sum() / mask.numel()).item()
                metrics["influence/mean_similarity"] = sims.mean().item()
                metrics["influence/selected_similarity"] = sims[keep_idx].mean().item()
                metrics["influence/mean_reward_margin"] = reward_margins.mean().item()
                metrics["influence/selected_reward_margin"] = reward_margins[keep_idx].mean().item()
                metrics["influence/mean_combined_score"] = combined_scores.mean().item()
                metrics["influence/selected_combined_score"] = combined_scores[keep_idx].mean().item()
                metrics["influence/alpha1"] = alpha1
                metrics["influence/alpha2"] = alpha2
                metrics["influence/progress01"] = progress

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        if self.args.rpo_alpha is not None:
            losses = losses + self.args.rpo_alpha * model_output.get("nll_loss", 0)
        if self.use_weighting and "policy_weights" in model_output:
            losses = losses * model_output["policy_weights"]
        if self.aux_loss_enabled and "aux_loss" in model_output:
            losses = losses + self.aux_loss_coef * model_output["aux_loss"]

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        metrics[f"{prefix}logps/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["chosen_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logps/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["rejected_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"]).detach().mean().item()
        )
        if self.args.rpo_alpha is not None:
            metrics[f"{prefix}nll_loss"] = (
                self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
            )
        if self.aux_loss_enabled:
            metrics[f"{prefix}aux_loss"] = (
                self.accelerator.gather_for_metrics(model_output["aux_loss"]).detach().mean().item()
            )

        return losses.mean(), metrics

    # ------------------------
    # Embedding helpers
    # ------------------------
    def _pool_hidden(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, completion_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooling = getattr(self.args, "embedding_pooling", "last_token")
        
        if pooling == "last_token":
            lengths = attention_mask.long().sum(dim=1) - 1
            return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), lengths]
        
        elif pooling == "mean":
            mask = attention_mask.unsqueeze(-1)
            summed = (hidden_states * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1e-6)
            return summed / denom
        
        elif pooling == "comp_mean":
            if completion_mask is not None:
                # 只对completion部分取平均
                mask = completion_mask.unsqueeze(-1)
                summed = (hidden_states * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp_min(1e-6)
                return summed / denom
            else:
                # Fallback to mean if no completion_mask provided
                mask = attention_mask.unsqueeze(-1)
                summed = (hidden_states * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp_min(1e-6)
                return summed / denom
        
        elif pooling == "comp_last":
            if completion_mask is not None:
                # 取completion部分的最后一个token
                # 找到每个序列中completion部分的最后一个位置
                comp_lengths = completion_mask.long().sum(dim=1)
                # 找到completion部分的起始位置（第一个1的位置）
                batch_size = completion_mask.size(0)
                comp_starts = torch.zeros(batch_size, dtype=torch.long, device=completion_mask.device)
                for i in range(batch_size):
                    nonzero_indices = completion_mask[i].nonzero(as_tuple=True)[0]
                    if len(nonzero_indices) > 0:
                        comp_starts[i] = nonzero_indices[0]
                
                # 计算completion部分的最后一个位置
                comp_ends = comp_starts + comp_lengths - 1
                comp_ends = torch.clamp(comp_ends, max=hidden_states.size(1) - 1)
                
                # 提取completion部分的最后一个token
                batch_indices = torch.arange(batch_size, device=hidden_states.device)
                return hidden_states[batch_indices, comp_ends]
            else:
                # Fallback to last_token if no completion_mask provided
                lengths = attention_mask.long().sum(dim=1) - 1
                return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), lengths]
        
        else:
            # Fallback to mean
            mask = attention_mask.unsqueeze(-1)
            summed = (hidden_states * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1e-6)
            return summed / denom

    def _direction_from_embeddings(self, chosen_embeds: Optional[torch.Tensor], rejected_embeds: Optional[torch.Tensor]) -> torch.Tensor:
        if chosen_embeds is None or rejected_embeds is None:
            raise RuntimeError("Embeddings not available; ensure return_embeddings=True in concatenated_forward.")
        return safe_normalize(chosen_embeds - rejected_embeds, dim=-1)

    # ------------------------
    # Override concatenated_forward to optionally return embeddings
    # ------------------------
    def concatenated_forward(
        self,
        model: PreTrainedModel,
        batch: dict[str, Union[list, torch.LongTensor]],
        is_ref_model: bool = False,
        return_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Wrap TRL's concatenated_forward to optionally return pooled embeddings for chosen/rejected.
        Backward-compatible: when return_embeddings=False, behavior matches parent.
        """
        # Call parent's implementation but request hidden states
        # Parent already enables output_hidden_states=True; ensure it here for safety
        out = super().concatenated_forward(model, batch, is_ref_model=is_ref_model)

        if not return_embeddings:
            return out

        # Reconstruct masks used inside parent's forward to pool hidden states
        num_examples = batch["prompt_input_ids"].shape[0]

        # We need the same concatenated attention mask to split completion regions; rebuild minimally
        concatenated = self.concatenated_inputs(batch, padding_value=self.padding_value)
        prompt_attention_mask = concatenated["prompt_attention_mask"]
        completion_attention_mask = concatenated["completion_attention_mask"]
        attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)

        # Build full-length completion mask aligned with concatenated sequence
        zeros_prompt = torch.zeros_like(prompt_attention_mask)
        full_completion_mask = torch.cat((zeros_prompt, completion_attention_mask), dim=1)

        # Get last hidden states from model output; for HF CausalLM this is outputs.hidden_states[-1]
        # TRL's parent enabled output_hidden_states=True, so model.last_hidden_state is not directly returned.
        # We run a lightweight no_grad forward to fetch hidden states if not present in out.
        hidden_states = None
        if hasattr(model, "last_hidden_state"):
            hidden_states = model.last_hidden_state  # unlikely
        if hidden_states is None:
            # Run one no_grad forward for hidden states if needed
            with torch.no_grad():
                input_ids = torch.cat((concatenated["prompt_input_ids"], concatenated["completion_input_ids"]), dim=1)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states[-1]

        # Split to chosen/rejected and pool with attention
        chosen_hidden = hidden_states[:num_examples]
        rejected_hidden = hidden_states[num_examples:]
        chosen_attn = attention_mask[:num_examples]
        rejected_attn = attention_mask[num_examples:]
        
        # Create full-length completion masks for comp_mean/comp_last pooling
        chosen_comp_mask = full_completion_mask[:num_examples]
        rejected_comp_mask = full_completion_mask[num_examples:]

        chosen_embed = self._pool_hidden(chosen_hidden, chosen_attn, chosen_comp_mask)
        rejected_embed = self._pool_hidden(rejected_hidden, rejected_attn, rejected_comp_mask)

        out["chosen_embeds"] = chosen_embed
        out["rejected_embeds"] = rejected_embed
        return out

    # ------------------------
    # Alpha scheduling helpers
    # ------------------------
    def _train_progress01(self) -> float:
        """Return training progress in [0,1]. Uses global_step/max_steps when available."""
        try:
            max_steps = getattr(self.state, "max_steps", None)
            global_step = getattr(self.state, "global_step", None)
            # print(f"max_steps: {max_steps}, global_step: {global_step}")
            if max_steps and max_steps > 0 and global_step is not None:
                return float(min(1.0, max(0.0, global_step / max_steps)))
        except Exception:
            pass
        return 0.0

    @staticmethod
    def _linear_schedule(start_value: float, end_value: float, progress01: float) -> float:
        progress01 = float(min(1.0, max(0.0, progress01)))
        return float(start_value + (end_value - start_value) * progress01)



def load_dpo_dataset(jsonl_path, do_shuffle=False, seed=42):
    """Load DPO dataset from JSONL file."""
    dataset = load_dataset("json", data_files=jsonl_path, split="train")
    
    def is_valid(example):
        return all(k in example for k in ["prompt", "chosen", "rejected"]) and \
               isinstance(example["prompt"], str) and isinstance(example["chosen"], str) and isinstance(example["rejected"], str)

    dataset = dataset.filter(is_valid)
    dataset = dataset.remove_columns([col for col in dataset.column_names if col not in ["prompt", "chosen", "rejected"]])

    if do_shuffle:
        print("[INFO] Shuffling training dataset")
        dataset = dataset.shuffle(seed=seed)
    return dataset


def main(script_args, training_args, model_args, local_args):
    """Main training function for InfDPO."""
    ################
    # Model & Tokenizer
    ###################
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
    )
    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
        )
    else:
        ref_model = None
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE
    if script_args.ignore_bias_buffers:
        # torch distributed hack
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]

    # Load the dataset
    train_dataset = load_dpo_dataset(local_args.train_file, do_shuffle=local_args.do_shuffle, seed=42)
    
    # Load eval_dataset for standard evaluation (optional)
    eval_dataset = None
    if getattr(local_args, "eval_file", None):
        eval_dataset = load_dpo_dataset(local_args.eval_file, do_shuffle=False, seed=42)
    
    # Load val_dataset for influence computation (required for InfDPO)
    val_dataset = None
    if getattr(local_args, "val_file", None):
        val_dataset = load_dpo_dataset(local_args.val_file, do_shuffle=False, seed=42)
    elif getattr(local_args, "eval_file", None):
        # If no separate val_file, use eval_file as val_dataset
        val_dataset = eval_dataset
        print("[WARNING] Using eval_file as val_dataset for influence computation. Consider providing a separate val_file.")
    else:
        print("[WARNING] No validation dataset provided. InfDPO will run without influence-based sample selection.")

    # Initialize the InfDPO trainer
    trainer = InfDPOTrainer(
        model,
        ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,  # For standard evaluation
        val_dataset=val_dataset,    # For influence computation
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # Train the model
    trainer.train()

    if training_args.eval_strategy != "no":
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Save and push to Hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


def make_parser(subparsers: argparse._SubParsersAction = None):
    """Create argument parser for InfDPO training."""
    dataclass_types = (ScriptArguments, InfDPOConfig, ModelConfig, LocalArgs)
    if subparsers is not None:
        parser = subparsers.add_parser("inf_dpo", help="Run the InfDPO training script", dataclass_types=dataclass_types)
    else:
        parser = TrlParser(dataclass_types)
    return parser


if __name__ == "__main__":
    parser = make_parser()
    # When using the trl cli, this script may be run with additional arguments, corresponding accelerate arguments.
    # To ensure that their parsing does not interfere with the script arguments, parse the arguments with
    # `return_remaining_strings=True`, then ignore the remaining strings.
    script_args, training_args, model_args, local_args, _ = parser.parse_args_and_config(
        return_remaining_strings=True
    )
    main(script_args, training_args, model_args, local_args)
