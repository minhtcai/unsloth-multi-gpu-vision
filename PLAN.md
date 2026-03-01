# Plan: Multi-GPU Vision RL with GRPO/GSPO

## Direction
Improve `single-vision2.py` to:
1. Run vision language models efficiently on multi-GPU (DDP)
2. Add GRPO (Group Relative Policy Optimization) training mode
3. Add GSPO (sequence-level importance sampling) training mode

## Steps

### 1. Multi-GPU Efficiency Improvements
- [x] Keep existing DDP bootstrap and gradient checkpointing patch
- [x] Add `bf16=True` for faster compute on Ampere+ GPUs
- [x] Scale `dataloader_num_workers` by `WORLD_SIZE` (avoid over-subscription)
- [x] Add optional DeepSpeed ZeRO-2 config (ds_config.json)
- [x] Reduce `dataloader_prefetch_factor` when workers scale (avoid OOM)

### 2. Add GRPO Mode
- [x] Import `GRPOTrainer`, `GRPOConfig` from trl
- [x] Call `PatchFastRL("GRPO", FastVisionModel)` before model load (for unsloth < 2025.12.9)
- [x] Convert dataset to GRPO format: `{"prompt": [...], "solution": "..."}`
- [x] Use custom `latex_reward_func` (LaTeX exact match)
- [x] Use `UnslothVisionDataCollator` with GRPOTrainer

### 3. Add GSPO Mode
- [x] Same as GRPO but with `importance_sampling_level="sequence"`, `loss_type="dr_grpo"`
- [x] GSPO = Qwen's variant, sequence-level importance weights

### 4. Mode Selection
- [x] Use `TRAIN_MODE` env var: `sft` | `grpo` | `gspo`
- [x] Default: `sft` (current behavior)

### 5. Cleanup
- [x] Merge key GRPO/GSPO usage into README
- [x] Delete UNSLOTH_GRPO_GSPO_REFERENCE.md

## References
- [Unsloth Vision RL](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/vision-reinforcement-learning-vlm-rl)
- [Unsloth GSPO](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/gspo-reinforcement-learning)
