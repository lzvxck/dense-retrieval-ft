"""Merge a LoRA adapter checkpoint into the base BGE-M3 model, producing a
standalone model directory loadable directly with BGEM3FlagModel/FlagModel
(no peft required to load it) — the format expected for a HF Hub upload.
"""
import argparse
import shutil
from pathlib import Path


def merge_lora(adapter_dir: Path, base_model: str, output_dir: Path) -> None:
    from transformers import AutoModel, AutoTokenizer
    from peft import PeftModel

    print(f"Loading base model ({base_model})...")
    base = AutoModel.from_pretrained(base_model)

    print(f"Loading LoRA adapter ({adapter_dir}) and merging...")
    merged = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = merged.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged backbone to {output_dir}...")
    merged.save_pretrained(str(output_dir))

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(output_dir))

    for head_file in ("colbert_linear.pt", "sparse_linear.pt"):
        src = adapter_dir / head_file
        if not src.exists():
            raise FileNotFoundError(f"Expected {src} — was this checkpoint trained with unified_finetuning?")
        shutil.copy2(src, output_dir / head_file)

    print(f"Done. Standalone model ready at {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter checkpoint into base BGE-M3 for standalone loading/upload."
    )
    parser.add_argument("--adapter", type=Path, default=Path("./output/bge-m3-finetuned"),
                        help="Path to the LoRA checkpoint dir (default: ./output/bge-m3-finetuned)")
    parser.add_argument("--base", default="BAAI/bge-m3",
                        help="Base model name or path (default: BAAI/bge-m3)")
    parser.add_argument("--output-dir", type=Path, default=Path("./output/bge-m3-merged"),
                        help="Output directory for the merged standalone model (default: ./output/bge-m3-merged)")
    args = parser.parse_args()

    if not args.adapter.exists():
        parser.error(f"Adapter checkpoint not found: {args.adapter}")

    merge_lora(args.adapter, args.base, args.output_dir)


if __name__ == "__main__":
    main()
