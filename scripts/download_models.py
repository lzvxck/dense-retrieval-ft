"""Download BGE-M3 and BGE Reranker weights from HuggingFace to ./models/."""
import argparse
from pathlib import Path

MODEL_MAP = {
    "bge-m3": "BAAI/bge-m3",
    "reranker": "BAAI/bge-reranker-v2-m3",
}

SIZE_WARNINGS = {
    "bge-m3": "~2.2 GB",
    "reranker": "~1.1 GB",
}

IGNORE_PATTERNS = ["*.msgpack", "*.h5", "flax_model*", "tf_model*", "rust_model*"]


def download_model(name: str, output_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    repo_id = MODEL_MAP[name]
    local_dir = output_dir / name
    print(f"\nDownloading {name} ({repo_id}) — estimated size: {SIZE_WARNINGS[name]}")
    print(f"Destination: {local_dir}")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Done: {name} → {local_dir}")
    return local_dir


def main():
    parser = argparse.ArgumentParser(description="Download BGE model weights from HuggingFace.")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_MAP.keys()) + ["all"],
        default=["all"], help="Models to download (default: all)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./models"),
                        help="Directory to save models (default: ./models)")
    args = parser.parse_args()

    models = list(MODEL_MAP.keys()) if "all" in args.models else args.models
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name in models:
        download_model(name, args.output_dir)

    print(f"\nAll downloads complete → {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
