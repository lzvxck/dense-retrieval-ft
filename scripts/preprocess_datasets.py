"""Convert HuggingFace cached datasets to FlagEmbedding JSONL format."""
import argparse
import json
import random
from pathlib import Path


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sample(records: list, n: int, seed: int) -> list:
    if n >= len(records):
        return records
    rng = random.Random(seed)
    return rng.sample(records, n)


def preprocess_bge_m3_data(cache_dir: Path, output_dir: Path, sample_size: int, seed: int) -> Path:
    """Shitao/bge-m3-data is already in FlagEmbedding format — just load and sample."""
    from datasets import load_dataset
    print("Loading Shitao/bge-m3-data (already in FlagEmbedding format)...")
    ds = load_dataset("Shitao/bge-m3-data", cache_dir=str(cache_dir), trust_remote_code=True)
    split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    print(f"  Loaded {len(split)} rows")

    records = []
    for row in split:
        if row.get("query") and row.get("pos") and row.get("neg"):
            records.append({"query": row["query"], "pos": row["pos"], "neg": row["neg"]})

    records = _sample(records, sample_size, seed)
    out = output_dir / "bge_m3_sample.jsonl"
    _write_jsonl(records, out)
    print(f"  Sampled {len(records)} rows → {out}")
    return out


def preprocess_msmarco(cache_dir: Path, output_dir: Path, sample_size: int, seed: int) -> Path:
    """Tevatron/msmarco-passage: convert positive_passages / negative_passages fields."""
    from datasets import load_dataset
    print("Loading Tevatron/msmarco-passage...")
    ds = load_dataset("Tevatron/msmarco-passage", split="train", cache_dir=str(cache_dir))
    print(f"  Loaded {len(ds)} rows")

    records = []
    for row in ds:
        pos_passages = row.get("positive_passages") or []
        neg_passages = row.get("negative_passages") or []
        if not pos_passages:
            continue
        pos = [p["text"] for p in pos_passages[:1]]
        neg = [n["text"] for n in neg_passages[:7]]
        if not neg:
            continue
        records.append({"query": row["query"], "pos": pos, "neg": neg})

    records = _sample(records, sample_size, seed)
    out = output_dir / "msmarco_sample.jsonl"
    _write_jsonl(records, out)
    print(f"  Converted {len(records)} rows → {out}")
    return out


def preprocess_hotpotqa(cache_dir: Path, output_dir: Path, sample_size: int, seed: int) -> Path:
    """sentence-transformers/hotpotqa triplet-20: anchor/positive/negative_1..20 fields."""
    from datasets import load_dataset
    print("Loading sentence-transformers/hotpotqa (triplet-20)...")
    ds = load_dataset(
        "sentence-transformers/hotpotqa", name="triplet-20",
        split="train", cache_dir=str(cache_dir)
    )
    print(f"  Loaded {len(ds)} rows")

    neg_cols = [f"negative_{i}" for i in range(1, 21)]

    records = []
    for row in ds:
        query = row.get("anchor", "")
        pos_text = row.get("positive", "")
        if not query or not pos_text:
            continue
        neg = [row[c] for c in neg_cols if c in row and row[c]][:7]
        if not neg:
            continue
        records.append({"query": query, "pos": [pos_text], "neg": neg})

    records = _sample(records, sample_size, seed)
    out = output_dir / "hotpotqa_sample.jsonl"
    _write_jsonl(records, out)
    print(f"  Converted {len(records)} rows → {out}")
    return out


def preprocess_miracl(cache_dir: Path, output_dir: Path, sample_size: int, seed: int, language: str = "en") -> Path:
    """miracl/miracl: positive_passages / negative_passages fields."""
    from datasets import load_dataset
    print(f"Loading miracl/miracl [{language}]...")
    ds = load_dataset(
        "miracl/miracl", name=language,
        split="train", cache_dir=str(cache_dir), trust_remote_code=True
    )
    print(f"  Loaded {len(ds)} rows")

    records = []
    for row in ds:
        pos_passages = row.get("positive_passages") or []
        neg_passages = row.get("negative_passages") or []
        if not pos_passages:
            continue
        pos = [p["text"] for p in pos_passages[:1]]
        neg = [n["text"] for n in neg_passages[:7]]
        if not neg:
            continue
        records.append({"query": row["query"], "pos": pos, "neg": neg})

    records = _sample(records, sample_size, seed)
    out = output_dir / f"miracl_{language}_sample.jsonl"
    _write_jsonl(records, out)
    print(f"  Converted {len(records)} rows → {out}")
    return out


PREPROCESSORS = {
    "bge-m3-data": preprocess_bge_m3_data,
    "msmarco": preprocess_msmarco,
    "hotpotqa": preprocess_hotpotqa,
    "miracl": preprocess_miracl,
}


def main():
    parser = argparse.ArgumentParser(description="Convert HF datasets to FlagEmbedding JSONL.")
    parser.add_argument("--dataset", required=True, choices=list(PREPROCESSORS.keys()))
    parser.add_argument("--cache-dir", type=Path, default=Path("./cache/datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("./data/train"))
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--language", default="en", help="Language for MIRACL (default: en)")
    args = parser.parse_args()

    fn = PREPROCESSORS[args.dataset]
    kwargs = {}
    if args.dataset == "miracl":
        kwargs["language"] = args.language

    fn(args.cache_dir, args.output_dir, args.sample_size, args.seed, **kwargs)


if __name__ == "__main__":
    main()
