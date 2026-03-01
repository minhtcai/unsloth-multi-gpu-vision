#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Vision-language model training with Unsloth + DDP
Supports SFT, GRPO, and GSPO modes on multi-GPU.
————————————————————————————————————————————————————————————
Usage:
  # SFT (default):
  accelerate launch --num_processes=2 single-vision2.py
  TRAIN_MODE=grpo accelerate launch --num_processes=2 single-vision2.py
  TRAIN_MODE=gspo accelerate launch --num_processes=2 single-vision2.py
  # or
  torchrun --nproc_per_node=2 single-vision2.py
"""

import os
import torch
from datasets import load_dataset
from transformers import TrainerCallback

# --------------------------- DDP bootstrap ---------------------------
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
RANK = int(os.environ.get("RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_DIST = WORLD_SIZE > 1

if IS_DIST:
    if not torch.distributed.is_initialized():
        torch.cuda.set_device(LOCAL_RANK)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    else:
        torch.cuda.set_device(LOCAL_RANK)

# Disable Unsloth compilation to avoid hanging in multi-GPU
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

# --------------------------- Train mode ------------------------------
# sft | grpo | gspo
TRAIN_MODE = os.environ.get("TRAIN_MODE", "sft").lower()
IS_RL = TRAIN_MODE in ("grpo", "gspo")

# =====================================================================
# ESSENTIAL PATCH: Fix Unsloth gradient checkpointing for DDP
# =====================================================================

def patch_unsloth_gradient_checkpointing():
    """Minimal patch to fix DDP reentrant backward issue."""
    try:
        import unsloth_zoo.gradient_checkpointing as unsloth_gc
        if hasattr(unsloth_gc, 'Unsloth_Gradient_Checkpointer'):
            CheckpointerClass = unsloth_gc.Unsloth_Gradient_Checkpointer
            original_backward = CheckpointerClass.backward

            @staticmethod
            def patched_backward(ctx, *args):
                """Skip nested backward call in DDP mode."""
                if WORLD_SIZE > 1 and torch.distributed.is_initialized():
                    original_torch_backward = torch.autograd.backward
                    def patched_torch_backward(*args, **kwargs):
                        return
                    torch.autograd.backward = patched_torch_backward
                    result = original_backward(ctx, *args)
                    torch.autograd.backward = original_torch_backward
                    return result
                else:
                    return original_backward(ctx, *args)

            CheckpointerClass.backward = patched_backward
            if RANK == 0:
                print("[Patch] ✅ Fixed Unsloth gradient checkpointing for DDP")
    except Exception as e:
        if RANK == 0:
            print(f"[Patch] ⚠️ Could not patch: {e}")

# Patch before importing unsloth
try:
    patch_unsloth_gradient_checkpointing()
except Exception:
    pass

from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator

# Patch again after import
try:
    patch_unsloth_gradient_checkpointing()
except Exception:
    pass

# PatchFastRL for GRPO/GSPO (vision models)
if IS_RL:
    try:
        from unsloth import PatchFastRL
        PatchFastRL("GRPO", FastVisionModel)
        if RANK == 0:
            print(f"[RL] PatchFastRL applied for {TRAIN_MODE.upper()}")
    except ImportError:
        if RANK == 0:
            print("[RL] PatchFastRL not found (unsloth may auto-patch)")

# --------------------------- User config -----------------------------
MODEL_PATH = "unsloth/Qwen3-VL-4B-Instruct"
LORA_RANK = 16
MAX_LEN = 512
LR = 2e-4
NUM_STEPS = 10
PER_DEVICE_BS = 2
GRAD_ACCUM = 2

# RL-specific
NUM_GENERATIONS = 4  # group size for GRPO/GSPO
MAX_COMPLETION_LEN = 512
RL_LR = 5e-6
RL_EPOCHS = 2

# Multi-GPU: scale workers by world size, cap to avoid OOM
NUM_WORKERS = min(24, max(4, 4 * WORLD_SIZE))
PREFETCH_FACTOR = min(8, max(2, 24 // WORLD_SIZE))

# ---------------------- 1) Load model/tokenizer ----------------------
device_map = {'': torch.cuda.current_device()} if torch.cuda.is_available() else None

model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_PATH,
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
    device_map=device_map,
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,
    finetune_language_layers=True,
    r=LORA_RANK,
    lora_alpha=LORA_RANK,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"],
    random_state=3407,
)

FastVisionModel.for_training(model)

# For GRPO/GSPO: left padding so completions concatenate correctly
if IS_RL and hasattr(tokenizer, "pad_token"):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

# -------------------- 2) Prepare dataset ----------------------
dataset = load_dataset("unsloth/LaTeX_OCR", split="train")
instruction = "Write the LaTeX representation for this image."


def convert_to_conversation(sample):
    """SFT format: full messages with assistant answer."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image", "image": sample["image"]}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["text"]}]
            }
        ]
    }


def convert_to_grpo_prompt(sample):
    """GRPO/GSPO format: prompt only + solution for reward."""
    return {
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image", "image": sample["image"]}
                ]
            }
        ],
        "solution": sample["text"],
    }


if IS_RL:
    from datasets import Dataset
    converted_dataset = Dataset.from_list([convert_to_grpo_prompt(s) for s in dataset])
else:
    converted_dataset = [convert_to_conversation(s) for s in dataset]

# -------------------- 3) Reward function for GRPO/GSPO --------------------
def latex_reward_func(completions, solution=None, **kwargs):
    """
    Reward: 1.0 if completion matches solution (normalized), else 0.0.
    completions: list of strings or list of message dicts with 'content'.
    """
    if solution is None:
        return [0.0] * len(completions)
    rewards = []
    sol = str(solution).strip()
    for c in completions:
        if isinstance(c, dict):
            text = c.get("content", "") or c.get("text", "")
            if isinstance(text, list):
                text = " ".join(t.get("text", "") for t in text if isinstance(t, dict))
        else:
            text = str(c).strip()
        # Normalize: strip whitespace, compare
        match = 1.0 if text.strip() == sol else 0.0
        rewards.append(float(match))
    return rewards


# -------------------- 4) Optional safety callback --------------------
class GradientGuard(TrainerCallback):
    """Skip a step if grad_norm explodes."""
    def on_step_end(self, args, state, control, **kwargs):
        gn = kwargs.get("logs", {}).get("grad_norm")
        if gn is None and state.log_history:
            gn = state.log_history[-1].get("grad_norm")
        if gn is not None and gn > 100:
            if RANK == 0:
                print(f"[Guard] grad_norm={gn:.1f} -> skip step {state.global_step}")
            control.should_skip_next_step = True

# --------------------- 5) Trainer & training --------------------
if IS_RL:
    from trl import GRPOTrainer, GRPOConfig

    # GSPO: importance_sampling_level="sequence", loss_type="dr_grpo"
    use_gspo = TRAIN_MODE == "gspo"

    training_args = GRPOConfig(
        output_dir="outputs",
        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=RL_EPOCHS,
        max_steps=NUM_STEPS if NUM_STEPS > 0 else -1,
        learning_rate=RL_LR,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.1,
        max_grad_norm=0.1,
        num_generations=NUM_GENERATIONS,
        max_prompt_length=MAX_LEN,
        max_completion_length=MAX_COMPLETION_LEN,
        temperature=0.9,
        epsilon=3e-4,
        epsilon_high=4e-4,
        logging_steps=1,
        seed=3407,
        report_to="none",
        remove_unused_columns=False,
        bf16=True,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=PREFETCH_FACTOR,
        # GSPO settings (Qwen variant)
        importance_sampling_level="sequence" if use_gspo else "token",
        loss_type="dr_grpo" if use_gspo else "grpo",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=converted_dataset,
        reward_funcs=latex_reward_func,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        callbacks=[GradientGuard()],
    )

    if RANK == 0:
        print(f"Starting {TRAIN_MODE.upper()} training...")
else:
    from trl import SFTTrainer, SFTConfig

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=converted_dataset,
        args=SFTConfig(
            per_device_train_batch_size=PER_DEVICE_BS,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=5,
            max_steps=NUM_STEPS,
            learning_rate=LR,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            dataset_num_proc=24,
            max_length=MAX_LEN,
            gradient_checkpointing=False,
            ddp_find_unused_parameters=False,
            packing=True,
            bf16=True,
            dataloader_num_workers=NUM_WORKERS,
            dataloader_pin_memory=True,
            dataloader_prefetch_factor=PREFETCH_FACTOR,
        ),
        callbacks=[GradientGuard()],
    )

    if RANK == 0:
        print("Starting SFT training...")

train_stats = trainer.train()

# --------------------- 6) Save model ------------------------
if RANK == 0:
    save_dir = f"lora_model_vision_{TRAIN_MODE}"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"✅ Training complete. Saved to {save_dir}")

# ----------------------- Graceful DDP cleanup ------------------------
if IS_DIST and torch.distributed.is_initialized():
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
