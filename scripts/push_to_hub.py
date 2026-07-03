"""Push a merged standalone model directory to the HuggingFace Hub."""
import argparse
from pathlib import Path


def push(model_dir: Path, repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        commit_message="Upload bge-m3-ir-research-lora-v1",
    )
    print(f"Pushed {model_dir} -> https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Push a merged model directory to the HF Hub.")
    parser.add_argument("--model-dir", type=Path, default=Path("./output/bge-m3-merged"),
                        help="Path to the merged model dir (default: ./output/bge-m3-merged)")
    parser.add_argument("--repo-id", required=True,
                        help="Target HF repo id, e.g. Lzvick/bge-m3-ir-research-lora-v1")
    parser.add_argument("--private", action="store_true",
                        help="Create/push as a private repo (default: public)")
    args = parser.parse_args()

    if not args.model_dir.exists():
        parser.error(f"Model directory not found: {args.model_dir}")

    push(args.model_dir, args.repo_id, args.private)


if __name__ == "__main__":
    main()
