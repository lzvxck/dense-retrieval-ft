"""Tests for all 7 hardware profiles in configs/hardware_profiles.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from configs.hardware_profiles import HardwareProfile, get_config


def test_all_profiles_load():
    for profile in HardwareProfile:
        cfg = get_config(profile)
        assert cfg is not None
        assert cfg.effective_batch_size > 0


def test_rtx_5070_uses_lora():
    cfg = get_config(HardwareProfile.RTX_5070_12GB)
    assert cfg.use_lora is True
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32


def test_rtx_5070_effective_batch():
    cfg = get_config(HardwareProfile.RTX_5070_12GB)
    assert cfg.effective_batch_size == 128
    assert cfg.per_device_train_batch_size == 4
    assert cfg.gradient_accumulation_steps == 32


def test_rtx_5070_has_deepspeed():
    cfg = get_config(HardwareProfile.RTX_5070_12GB)
    assert cfg.deepspeed_config is not None
    assert "zero3" in cfg.deepspeed_config or "ds_zero3" in cfg.deepspeed_config


def test_rtx_5070_deepspeed_file_exists():
    cfg = get_config(HardwareProfile.RTX_5070_12GB)
    ds_path = Path(__file__).parent.parent / cfg.deepspeed_config
    assert ds_path.exists(), f"DeepSpeed config not found: {ds_path}"


def test_high_vram_profiles_no_lora():
    for profile in [
        HardwareProfile.A100_40GB_1x, HardwareProfile.A100_40GB_4x,
        HardwareProfile.A100_80GB_4x, HardwareProfile.H100_80GB_1x,
        HardwareProfile.H100_80GB_4x,
    ]:
        cfg = get_config(profile)
        assert cfg.use_lora is False, f"{profile} should not use LoRA"


def test_effective_batch_formula():
    for profile in HardwareProfile:
        cfg = get_config(profile)
        expected = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps * cfg.n_gpus
        assert cfg.effective_batch_size == expected, (
            f"{profile}: {cfg.per_device_train_batch_size} * "
            f"{cfg.gradient_accumulation_steps} * {cfg.n_gpus} != {cfg.effective_batch_size}"
        )
