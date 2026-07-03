"""CLI: parse raw documents → cleaned chunks JSONL."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.parse import parse_corpus
from src.clean import clean_text, is_garbage, deduplicate_sections
from src.chunk import build_chunk_store
import json


def main():
    parser = argparse.ArgumentParser(description="Parse documents → chunks JSONL.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Directory containing raw documents (PDF, DOCX, HTML, MD, TXT)")
    parser.add_argument("--output", type=Path, default=Path("./data/chunks/chunks.jsonl"),
                        help="Output chunks JSONL path (default: ./data/chunks/chunks.jsonl)")
    parser.add_argument("--sections-output", type=Path, default=None,
                        help="Optional path to save raw sections before chunking")
    parser.add_argument("--strategy", choices=["recursive", "semantic"], default="recursive",
                        help="Chunking strategy (default: recursive)")
    parser.add_argument("--chunk-size", type=int, default=400,
                        help="Approximate chunk size in tokens (default: 400)")
    parser.add_argument("--overlap", type=int, default=50,
                        help="Chunk overlap in tokens (default: 50)")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input directory does not exist: {args.input}")

    # Parse documents
    sections_path = args.sections_output or args.output.parent / "sections.jsonl"
    print(f"Parsing documents from {args.input}...")
    n_sections = parse_corpus(args.input, sections_path)

    if n_sections == 0:
        print("No sections parsed. Check that input directory contains supported files.")
        sys.exit(1)

    # Load sections, clean, deduplicate
    with open(sections_path, encoding="utf-8") as f:
        sections = [json.loads(line) for line in f if line.strip()]

    print(f"Cleaning {len(sections)} sections...")
    cleaned = []
    for s in sections:
        text = clean_text(s["text"])
        if not is_garbage(text):
            s["text"] = text
            cleaned.append(s)

    print(f"After cleaning: {len(cleaned)} sections (removed {len(sections) - len(cleaned)} garbage)")
    deduped = deduplicate_sections(cleaned)
    print(f"After dedup: {len(deduped)} sections (removed {len(cleaned) - len(deduped)} duplicates)")

    # Chunk
    print(f"Chunking with strategy='{args.strategy}'...")
    build_chunk_store(deduped, args.output, strategy=args.strategy,
                      chunk_size=args.chunk_size, overlap=args.overlap)


if __name__ == "__main__":
    main()
