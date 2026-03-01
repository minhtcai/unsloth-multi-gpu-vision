# unsloth-multi-gpu-vision

Train Qwen3-VL with Unsloth on multi-GPU. Supports **SFT**, **GRPO**, and **GSPO** (reinforcement learning).

## Features

- Multi-GPU DDP training (tested on 2x L4)
- SFT (supervised fine-tuning)
- GRPO (Group Relative Policy Optimization) — DeepSeek's RL for reasoning
- GSPO (sequence-level importance sampling) — Qwen/Alibaba variant
- DeepSpeed ZeRO-2 support
- Unsloth gradient checkpointing patch for DDP

## Usage

### SFT (default)
```bash
accelerate launch --num_processes=2 single-vision2.py
# or
torchrun --nproc_per_node=2 single-vision2.py
```

### GRPO
```bash
TRAIN_MODE=grpo accelerate launch --num_processes=2 single-vision2.py
```

### GSPO
```bash
TRAIN_MODE=gspo accelerate launch --num_processes=2 single-vision2.py
```

### With DeepSpeed ZeRO-2
```bash
accelerate launch --num_processes=2 --use_deepspeed --deepspeed_config_file ds_config.json single-vision2.py
```

## Notes

1. First run: use single GPU so Unsloth compiles into `unsloth_compiled_cache`
2. Multi-GPU: `UNSLOTH_COMPILE_DISABLE=1` is set in script to avoid DDP hang
3. GRPO/GSPO: dataset uses `prompt` (messages+images) and `solution` for reward
4. GSPO uses `importance_sampling_level="sequence"` and `loss_type="dr_grpo"`

## References

- [Unsloth Vision RL](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/vision-reinforcement-learning-vlm-rl)
- [Unsloth GSPO](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/gspo-reinforcement-learning)
