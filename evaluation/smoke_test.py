"""Quick sanity check: does the LoRA fine-tune actually separate pos/neg pairs
better than the baseline BGE-M3, on a handful of held-out examples?

Merges the LoRA adapter in memory (no merged model is written to disk) and
compares query-to-positive vs query-to-negative cosine similarity margins.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel


def load_samples(val_path: Path, n_samples: int) -> list[dict]:
    samples = []
    with open(val_path, encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= n_samples:
                break
    return samples


def embed(model, tokenizer, texts: list[str], device: str) -> torch.Tensor:
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    cls = out.last_hidden_state[:, 0]
    return F.normalize(cls, dim=-1)


def mean_margin(model, tokenizer, samples: list[dict], device: str) -> float:
    margins = []
    for s in samples:
        query, pos, negs = s["query"], s["pos"][0], s["neg"]
        embs = embed(model, tokenizer, [query, pos] + negs, device)
        q_emb, pos_emb, neg_embs = embs[0], embs[1], embs[2:]
        pos_sim = (q_emb @ pos_emb).item()
        neg_sim = (q_emb @ neg_embs.T).mean().item()
        margins.append(pos_sim - neg_sim)
    return sum(margins) / len(margins)


def main():
    parser = argparse.ArgumentParser(description="Sanity-check a LoRA fine-tune against the baseline BGE-M3.")
    parser.add_argument("--adapter", default="./output/bge-m3-finetuned",
                        help="Path to the LoRA checkpoint dir (default: ./output/bge-m3-finetuned)")
    parser.add_argument("--base", default="BAAI/bge-m3",
                        help="Base model name or path (default: BAAI/bge-m3)")
    parser.add_argument("--val-data", default="./data/val/val.jsonl",
                        help="Held-out JSONL with query/pos/neg fields (default: ./data/val/val.jsonl)")
    parser.add_argument("--n-samples", type=int, default=20,
                        help="Number of validation samples to check (default: 20)")
    args = parser.parse_args()

    val_path = Path(args.val_data)
    if not val_path.exists():
        parser.error(f"Validation data not found: {val_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = load_samples(val_path, args.n_samples)
    print(f"Loaded {len(samples)} samples from {val_path}")

    print(f"Loading tokenizer + baseline model ({args.base})...")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    baseline = AutoModel.from_pretrained(args.base).to(device).eval()

    print(f"Loading base model + merging LoRA adapter ({args.adapter})...")
    finetuned = AutoModel.from_pretrained(args.base)
    finetuned = PeftModel.from_pretrained(finetuned, args.adapter)
    finetuned = finetuned.merge_and_unload().to(device).eval()

    print("Scoring baseline...")
    baseline_margin = mean_margin(baseline, tokenizer, samples, device)
    print("Scoring fine-tuned...")
    finetuned_margin = mean_margin(finetuned, tokenizer, samples, device)

    print("\n" + "=" * 50)
    print(f"{'Model':<20} | {'Mean pos-neg margin':>20}")
    print("-" * 50)
    print(f"{'baseline':<20} | {baseline_margin:>20.4f}")
    print(f"{'finetuned (LoRA)':<20} | {finetuned_margin:>20.4f}")
    print("=" * 50)

    if finetuned_margin > baseline_margin:
        print(f"\nFine-tune widened the margin by {finetuned_margin - baseline_margin:.4f} — looks like it learned something.")
    else:
        print(f"\nFine-tune margin is {finetuned_margin - baseline_margin:.4f} vs baseline — no improvement, worth investigating.")


if __name__ == "__main__":
    main()
