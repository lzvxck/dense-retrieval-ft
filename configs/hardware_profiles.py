from dataclasses import dataclass, field
from enum import Enum


class HardwareProfile(str, Enum):
    RTX_5070_12GB = "rtx_5070_12gb"
    RTX_4090_24GB = "rtx_4090_24gb"
    A100_40GB_1x  = "a100_40gb_1x"
    A100_40GB_4x  = "a100_40gb_4x"
    A100_80GB_4x  = "a100_80gb_4x"
    H100_80GB_1x  = "h100_80gb_1x"
    H100_80GB_4x  = "h100_80gb_4x"


@dataclass
class TrainingConfig:
    profile: HardwareProfile
    n_gpus: int
    vram_per_gpu_gb: int
    use_lora: bool
    lora_r: int = 0
    lora_alpha: int = 0
    lora_dropout: float = 0.1
    lora_target_modules: list = field(default_factory=lambda: ["query", "key", "value", "dense"])
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 32
    query_max_len: int = 512
    passage_max_len: int = 512
    learning_rate: float = 1e-5
    num_train_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    temperature: float = 0.02
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    negatives_cross_device: bool = False
    deepspeed_config: str = ""
    train_group_size: int = 8

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps * self.n_gpus

    def summary(self) -> str:
        mode = f"LoRA r={self.lora_r}" if self.use_lora else "Full Fine-Tuning"
        return (
            f"Profile: {self.profile.value} | {self.n_gpus}x GPU {self.vram_per_gpu_gb}GB | "
            f"{mode} | effective_batch={self.effective_batch_size} | "
            f"lr={self.learning_rate} | epochs={self.num_train_epochs}"
        )


HARDWARE_CONFIGS: dict[HardwareProfile, TrainingConfig] = {

    HardwareProfile.RTX_5070_12GB: TrainingConfig(
        profile=HardwareProfile.RTX_5070_12GB,
        n_gpus=1,
        vram_per_gpu_gb=12,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=32,
        query_max_len=256,
        passage_max_len=256,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=True,
        negatives_cross_device=False,
        deepspeed_config="configs/ds_zero3_cpu_offload.json",
        train_group_size=8,
    ),

    HardwareProfile.RTX_4090_24GB: TrainingConfig(
        profile=HardwareProfile.RTX_4090_24GB,
        n_gpus=1,
        vram_per_gpu_gb=24,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=16,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=True,
        negatives_cross_device=False,
        deepspeed_config="configs/ds_zero2.json",
        train_group_size=8,
    ),

    HardwareProfile.A100_40GB_1x: TrainingConfig(
        profile=HardwareProfile.A100_40GB_1x,
        n_gpus=1,
        vram_per_gpu_gb=40,
        use_lora=False,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=8,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=True,
        negatives_cross_device=False,
        deepspeed_config="configs/ds_zero1.json",
        train_group_size=8,
    ),

    HardwareProfile.A100_40GB_4x: TrainingConfig(
        profile=HardwareProfile.A100_40GB_4x,
        n_gpus=4,
        vram_per_gpu_gb=40,
        use_lora=False,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=False,
        negatives_cross_device=True,
        deepspeed_config="configs/ds_zero1.json",
        train_group_size=8,
    ),

    HardwareProfile.A100_80GB_4x: TrainingConfig(
        profile=HardwareProfile.A100_80GB_4x,
        n_gpus=4,
        vram_per_gpu_gb=80,
        use_lora=False,
        per_device_train_batch_size=32,
        gradient_accumulation_steps=1,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=False,
        negatives_cross_device=True,
        deepspeed_config="configs/ds_zero1.json",
        train_group_size=8,
    ),

    HardwareProfile.H100_80GB_1x: TrainingConfig(
        profile=HardwareProfile.H100_80GB_1x,
        n_gpus=1,
        vram_per_gpu_gb=80,
        use_lora=False,
        per_device_train_batch_size=64,
        gradient_accumulation_steps=2,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=1e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=False,
        negatives_cross_device=False,
        deepspeed_config="configs/ds_zero1.json",
        train_group_size=8,
    ),

    HardwareProfile.H100_80GB_4x: TrainingConfig(
        profile=HardwareProfile.H100_80GB_4x,
        n_gpus=4,
        vram_per_gpu_gb=80,
        use_lora=False,
        per_device_train_batch_size=64,
        gradient_accumulation_steps=1,
        query_max_len=512,
        passage_max_len=512,
        learning_rate=2e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        temperature=0.02,
        bf16=True,
        gradient_checkpointing=False,
        negatives_cross_device=True,
        deepspeed_config="configs/ds_zero1.json",
        train_group_size=8,
    ),
}


def get_config(profile: HardwareProfile) -> TrainingConfig:
    return HARDWARE_CONFIGS[profile]
