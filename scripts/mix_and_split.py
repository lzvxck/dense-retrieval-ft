"""Merge domain + general training data, shuffle, and split into train/val."""
import argparse
import json
import random
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def validate_record(record: dict) -> bool:
    return (
        isinstance(record.get("query"), str) and record["query"]
        and isinstance(record.get("pos"), list) and len(record["pos"]) > 0
        and isinstance(record.get("neg"), list) and len(record["neg"]) > 0
    )


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Mix domain + general JSONL files and create train/val splits."
    )
    parser.add_argument("--domain", type=Path, action="append", default=[],
                        metavar="PATH", help="Domain JSONL file(s) (can repeat)")
    parser.add_argument("--general", type=Path, action="append", default=[],
                        metavar="PATH", help="General JSONL file(s) (can repeat)")
    parser.add_argument("--output-train", type=Path, default=Path("./data/train/train_mixed.jsonl"))
    parser.add_argument("--output-val", type=Path, default=Path("./data/val/val_mixed.jsonl"))
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="Fraction of combined data for validation (default: 0.05)")
    parser.add_argument("--general-ratio", type=float, default=0.15,
                        help="Target fraction of general data in combined set (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.domain:
        parser.error("At least one --domain file is required.")

    rng = random.Random(args.seed)

    # Load domain
    domain_records: list[dict] = []
    domain_sources: list[tuple[str, int]] = []
    for path in args.domain:
        if not path.exists():
            print(f"WARNING: Domain file not found, skipping: {path}")
            continue
        all_rows = load_jsonl(path)
        rows = [r for r in all_rows if validate_record(r)]
        skipped = len(all_rows) - len(rows)
        if skipped:
            print(f"  WARNING: Skipped {skipped} malformed rows in {path}")
        domain_records.extend(rows)
        domain_sources.append((str(path), len(rows)))

    n_domain = len(domain_records)
    if n_domain == 0:
        raise ValueError("No valid domain records found.")

    # Load general
    all_general: list[dict] = []
    general_sources: list[tuple[str, int, int]] = []
    for path in args.general:
        if not path.exists():
            print(f"WARNING: General file not found, skipping: {path}")
            continue
        rows = [r for r in load_jsonl(path) if validate_record(r)]
        all_general.extend(rows)
        general_sources.append((str(path), len(rows), 0))

    # Compute how many general rows to include
    n_general_target = round(n_domain * args.general_ratio / (1 - args.general_ratio))
    if len(all_general) < n_general_target:
        print(f"WARNING: Only {len(all_general)} general rows available, target was {n_general_target}. Using all.")
        sampled_general = all_general
    else:
        sampled_general = rng.sample(all_general, n_general_target)

    # Track per-source sampling counts (approximate)
    for i, (path, total, _) in enumerate(general_sources):
        ratio = total / len(all_general) if all_general else 0
        sampled = round(len(sampled_general) * ratio)
        general_sources[i] = (path, total, sampled)

    # Combine, shuffle, split
    combined = domain_records + sampled_general
    rng.shuffle(combined)

    n_val = max(1, round(len(combined) * args.val_ratio))
    val_records = combined[:n_val]
    train_records = combined[n_val:]

    write_jsonl(train_records, args.output_train)
    write_jsonl(val_records, args.output_val)

    # Summary
    actual_general_ratio = len(sampled_general) / len(combined) * 100 if combined else 0
    print("\n" + "=" * 50)
    print("Mix and Split Summary")
    print("=" * 50)
    print(f"{'Source':<40} {'Rows':>6}")
    print("-" * 50)
    for path, count in domain_sources:
        print(f"  domain: {Path(path).name:<34} {count:>6}")
    for path, total, sampled in general_sources:
        print(f"  general: {Path(path).name:<33} {sampled:>6}  (sampled from {total})")
    print("-" * 50)
    print(f"  {'Total combined':<38} {len(combined):>6}")
    print(f"  {'Train':<38} {len(train_records):>6}  ({100 - args.val_ratio*100:.0f}%)")
    print(f"  {'Val':<38} {n_val:>6}  ({args.val_ratio*100:.0f}%)")
    print(f"  {'General ratio':<38} {actual_general_ratio:.1f}%")
    print("=" * 50)
    print(f"Train -> {args.output_train}")
    print(f"Val   -> {args.output_val}")


if __name__ == "__main__":
    main()
