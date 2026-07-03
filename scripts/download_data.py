"""Download HuggingFace datasets to local cache for BGE-M3 fine-tuning pipeline."""
import argparse
from pathlib import Path

DATASET_REGISTRY = {
    "bge-m3-data": {
        "hf_id": "Shitao/bge-m3-data",
        "license": "Unspecified (check before commercial use)",
        "size_warning": "~24 GB — large download, ensure sufficient disk space",
        "type": "train",
        "kwargs": {},
    },
    "msmarco": {
        "hf_id": "Tevatron/msmarco-passage",
        "license": "Apache 2.0",
        "size_warning": "~1.73 GB",
        "type": "train",
        "kwargs": {},
    },
    "hotpotqa": {
        "hf_id": "sentence-transformers/hotpotqa",
        "license": "CC-BY-SA-4.0",
        "size_warning": "~1.04 GB",
        "type": "train",
        "kwargs": {"name": "triplet-20"},
    },
    "miracl": {
        "hf_id": "miracl/miracl",
        "license": "Apache 2.0",
        "size_warning": "~16 GB corpus across 16 languages — very large, use --language to restrict",
        "type": "train",
        "kwargs": {"name": "en"},
    },
    "mldr": {
        "hf_id": "Shitao/MLDR",
        "license": "MIT",
        "size_warning": "~9.98 GB — long-document dataset",
        "type": "train",
        "kwargs": {},
    },
}

BEIR_FAST = ["BeIR/scifact", "BeIR/nfcorpus", "BeIR/fiqa", "BeIR/trec-covid"]
BEIR_ALL = BEIR_FAST + [
    "BeIR/msmarco", "BeIR/nq", "BeIR/hotpotqa", "BeIR/arguana",
    "BeIR/touche-2020", "BeIR/cqadupstack", "BeIR/quora",
    "BeIR/dbpedia-entity", "BeIR/scidocs", "BeIR/fever", "BeIR/climate-fever",
]


def download_dataset(hf_id: str, cache_dir: Path, dry_run: bool = False, **kwargs) -> None:
    from datasets import load_dataset

    print(f"  Downloading: {hf_id}")
    if dry_run:
        print(f"  [DRY RUN] Would download {hf_id} to {cache_dir}")
        return

    try:
        load_dataset(hf_id, cache_dir=str(cache_dir), trust_remote_code=True, **kwargs)
        print(f"  Cached: {hf_id}")
    except Exception as e:
        print(f"  WARNING: Failed to download {hf_id}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download datasets for BGE-M3 fine-tuning.")
    parser.add_argument(
        "--datasets", nargs="+",
        choices=list(DATASET_REGISTRY.keys()) + ["beir-fast", "beir-all"],
        default=["bge-m3-data", "msmarco", "beir-fast"],
        help="Datasets to download",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("./cache/datasets"))
    parser.add_argument("--language", default="en", help="Language for MIRACL (default: en)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be downloaded")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)

    datasets_to_download = []
    for name in args.datasets:
        if name == "beir-fast":
            datasets_to_download.extend(("__beir__", hf) for hf in BEIR_FAST)
        elif name == "beir-all":
            datasets_to_download.extend(("__beir__", hf) for hf in BEIR_ALL)
        else:
            datasets_to_download.append((name, None))

    for name, beir_hf_id in datasets_to_download:
        if name == "__beir__":
            hf_id = beir_hf_id
            print(f"\n[BEIR eval] {hf_id} | License: CC-BY-SA-4.0")
            download_dataset(hf_id, args.cache_dir, dry_run=args.dry_run)
            # Also download qrels
            qrels_id = hf_id + "-qrels"
            try:
                download_dataset(qrels_id, args.cache_dir, dry_run=args.dry_run)
            except Exception:
                pass
        else:
            info = DATASET_REGISTRY[name]
            print(f"\n[{name}] {info['hf_id']}")
            print(f"  License: {info['license']}")
            print(f"  Size: {info['size_warning']}")

            kwargs = dict(info["kwargs"])
            if name == "miracl":
                kwargs["name"] = args.language

            if "24 GB" in info["size_warning"] or "16 GB" in info["size_warning"] or "9.98 GB" in info["size_warning"]:
                if not args.dry_run:
                    confirm = input(f"  Confirm large download ({info['size_warning']})? [y/N]: ").strip().lower()
                    if confirm != "y":
                        print(f"  Skipped {name}.")
                        continue

            download_dataset(info["hf_id"], args.cache_dir, dry_run=args.dry_run, **kwargs)

    print(f"\nDownload complete. Cache: {args.cache_dir.resolve()}")


if __name__ == "__main__":
    main()
