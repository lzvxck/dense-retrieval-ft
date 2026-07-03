"""
Single entry point for BGE-M3 fine-tuning across all hardware profiles.

Usage (RTX 5070, Windows — no DeepSpeed):
    python train.py --profile rtx_5070_12gb --data ./data/train/train_mixed.jsonl --no-deepspeed

Usage (Linux / WSL2 with ZeRO-3):
    python train.py --profile rtx_5070_12gb --data ./data/train/train_mixed.jsonl

Use --dry-run to print the torchrun command without executing.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

# Windows: PyTorch distributed TCPStore defaults to libuv but the Windows wheel
# is built without it — must disable before torchrun spawns worker processes.
os.environ.setdefault("USE_LIBUV", "0")

sys.path.insert(0, str(Path(__file__).parent))

from configs.hardware_profiles import HardwareProfile, get_config, TrainingConfig

MODULE = "pipeline.train_m3_lora"


def build_training_args(
    cfg: TrainingConfig,
    data_path: str,
    output_dir: str,
    model: str,
    no_deepspeed: bool = False,
) -> list[str]:
    """Returns args that follow 'torchrun ... -m MODULE' on the command line."""
    args = [
        "--model_name_or_path", model,
        "--train_data", data_path,
        "--output_dir", output_dir,
        "--train_group_size", str(cfg.train_group_size),
        "--query_max_len", str(cfg.query_max_len),
        "--passage_max_len", str(cfg.passage_max_len),
        "--pad_to_multiple_of", "8",
        "--query_instruction_for_retrieval",
            "Represent this sentence for searching relevant passages: ",
        "--query_instruction_format", "{}",
        "--unified_finetuning", "True",
        "--use_self_distill", "True",
        "--fix_encoder", "False",
        "--self_distill_start_step", "0",
        "--learning_rate", str(cfg.learning_rate),
        "--bf16", str(cfg.bf16).lower(),
        "--fp16", str(cfg.fp16).lower(),
        "--num_train_epochs", str(cfg.num_train_epochs),
        "--per_device_train_batch_size", str(cfg.per_device_train_batch_size),
        "--gradient_accumulation_steps", str(cfg.gradient_accumulation_steps),
        "--dataloader_drop_last", "True",
        "--warmup_ratio", str(cfg.warmup_ratio),
        "--weight_decay", str(cfg.weight_decay),
        "--negatives_cross_device", str(cfg.negatives_cross_device).lower(),
        "--temperature", str(cfg.temperature),
        "--sentence_pooling_method", "cls",
        "--normalize_embeddings", "True",
        "--kd_loss_type", "m3_kd_loss",
        "--logging_steps", "10",
        "--save_steps", "500",
    ]

    if cfg.gradient_checkpointing:
        args.append("--gradient_checkpointing")

    if cfg.deepspeed_config and not no_deepspeed:
        args += ["--deepspeed", cfg.deepspeed_config]

    if cfg.use_lora:
        args += [
            "--use_lora", "True",
            "--lora_rank", str(cfg.lora_r),
            "--lora_alpha", str(cfg.lora_alpha),
            "--lora_dropout", str(cfg.lora_dropout),
        ]

    return args


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 fine-tuning launcher.")
    parser.add_argument("--profile", required=True,
                        choices=[p.value for p in HardwareProfile],
                        help="Hardware profile (determines LoRA, batch size, DeepSpeed config)")
    parser.add_argument("--data", required=True,
                        help="Path to training JSONL (FlagEmbedding format)")
    parser.add_argument("--output-dir", default="./output/bge-m3-finetuned",
                        help="Output directory for checkpoints (default: ./output/bge-m3-finetuned)")
    parser.add_argument("--model", default="BAAI/bge-m3",
                        help="Base model name or local path (default: BAAI/bge-m3)")
    parser.add_argument("--no-deepspeed", action="store_true",
                        help="Skip DeepSpeed even if the profile specifies it (required on Windows)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the torchrun command without executing")
    args = parser.parse_args()

    profile = HardwareProfile(args.profile)
    cfg = get_config(profile)

    print(cfg.summary())
    print(f"Effective global batch size: {cfg.effective_batch_size}")
    print(f"Training data: {args.data}")
    print(f"Output: {args.output_dir}")
    if args.no_deepspeed:
        print("DeepSpeed: disabled (--no-deepspeed)")

    training_args = build_training_args(
        cfg, args.data, args.output_dir, args.model, no_deepspeed=args.no_deepspeed
    )

    # Single-GPU on Windows: bypass torchrun to avoid TCPStore libuv issue.
    # HF Trainer detects LOCAL_RANK=-1 (absent) and runs non-distributed.
    if cfg.n_gpus == 1:
        cmd = [sys.executable, "-m", MODULE] + training_args
        launch_mode = "direct (single-GPU, no torchrun)"
    else:
        cmd = [
            "torchrun",
            f"--nproc_per_node={cfg.n_gpus}",
            "--nnodes=1",
            "-m", MODULE,
        ] + training_args
        launch_mode = f"torchrun ({cfg.n_gpus} GPUs)"

    print(f"\nLaunch mode: {launch_mode}")
    print(" ".join(cmd))

    if args.dry_run:
        print("\n[DRY RUN] Command printed above. Exiting without executing.")
        return

    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
