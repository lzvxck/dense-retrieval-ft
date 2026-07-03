"""M3 encoder-only fine-tuning with optional PEFT LoRA.

Intercepts --use_lora / --lora_rank / --lora_alpha / --lora_dropout
and --overwrite_output_dir (removed in transformers 5.x) before
passing remaining args to FlagEmbedding's HfArgumentParser.
"""
import argparse
import sys
import logging
from typing import Tuple

from transformers import HfArgumentParser, PreTrainedTokenizer

from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
    EncoderOnlyEmbedderM3DataArguments,
    EncoderOnlyEmbedderM3TrainingArguments,
    EncoderOnlyEmbedderM3ModelArguments,
    EncoderOnlyEmbedderM3Runner,
)
from FlagEmbedding.abc.finetune.embedder import AbsEmbedderModel, AbsEmbedderTrainer

logger = logging.getLogger(__name__)

# transformers 5.x removed Trainer.tokenizer entirely (replaced by processing_class),
# but FlagEmbedding's EncoderOnlyEmbedderM3Trainer._save() still reads self.tokenizer.
if not hasattr(AbsEmbedderTrainer, "tokenizer"):
    AbsEmbedderTrainer.tokenizer = property(lambda self: self.processing_class)


class M3LoraRunner(EncoderOnlyEmbedderM3Runner):
    """M3 runner that applies PEFT LoRA to the XLM-RoBERTa backbone."""

    def __init__(self, model_args, data_args, training_args,
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.1):
        # Store before super().__init__() because that calls load_tokenizer_and_model()
        self._lora_r = lora_r
        self._lora_alpha = lora_alpha
        self._lora_dropout = lora_dropout
        super().__init__(model_args, data_args, training_args)

    def load_tokenizer_and_model(self) -> Tuple[PreTrainedTokenizer, AbsEmbedderModel]:
        from peft import LoraConfig, get_peft_model, TaskType

        tokenizer, model = super().load_tokenizer_and_model()

        lora_config = LoraConfig(
            r=self._lora_r,
            lora_alpha=self._lora_alpha,
            lora_dropout=self._lora_dropout,
            target_modules=["query", "key", "value"],
            task_type=TaskType.FEATURE_EXTRACTION,
            bias="none",
        )
        # model.model is the XLM-RoBERTa backbone; colbert_linear / sparse_linear stay trainable
        model.model = get_peft_model(model.model, lora_config)
        model.model.print_trainable_parameters()
        return tokenizer, model


def main():
    # Pre-parse args unknown to FlagEmbedding's HfArgumentParser
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--use_lora", type=str, default="False")
    pre.add_argument("--lora_rank", type=int, default=16)
    pre.add_argument("--lora_alpha", type=int, default=32)
    pre.add_argument("--lora_dropout", type=float, default=0.1)
    pre.add_argument("--overwrite_output_dir", action="store_true")
    lora_ns, remaining = pre.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining

    parser = HfArgumentParser((
        EncoderOnlyEmbedderM3ModelArguments,
        EncoderOnlyEmbedderM3DataArguments,
        EncoderOnlyEmbedderM3TrainingArguments,
    ))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    use_lora = lora_ns.use_lora.lower() == "true"

    if use_lora:
        runner = M3LoraRunner(
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
            lora_r=lora_ns.lora_rank,
            lora_alpha=lora_ns.lora_alpha,
            lora_dropout=lora_ns.lora_dropout,
        )
    else:
        runner = EncoderOnlyEmbedderM3Runner(
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
        )
    runner.run()


if __name__ == "__main__":
    main()
