"""
Fast local query generation without an API key — for pipeline testing.
Generates 3 question variants per chunk using sentence extraction + templates.
Output format is identical to pipeline/generate_queries.py (FlagEmbedding pairs JSONL).

Usage:
    python scripts/generate_queries_local.py \
        --chunks ./data/chunks/chunks.jsonl \
        --output ./data/queries/pairs.jsonl \
        --n-queries 3
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def extract_key_sentence(text: str) -> str:
    """Return the most content-rich sentence from the chunk."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) >= 6]
    if not sentences:
        return text[:200]
    # Prefer sentences with uppercase words (likely contain terms/names)
    scored = [(s, sum(1 for w in s.split() if w[0].isupper() and len(w) > 1)) for s in sentences]
    scored.sort(key=lambda x: -x[1])
    return scored[0][0][:300]


def extract_noun_phrases(text: str) -> list[str]:
    """Extract plausible key terms (capitalized multi-word phrases, acronyms)."""
    # Acronyms: BGE-M3, DPR, ANCE, etc.
    acronyms = re.findall(r'\b[A-Z][A-Z0-9\-]{1,10}\b', text)
    # Capitalized phrases (2-3 words)
    cap_phrases = re.findall(r'\b([A-Z][a-z]+(?: [A-Z][a-z]+){1,2})\b', text)
    # Quoted terms
    quoted = re.findall(r'"([^"]{3,40})"', text)
    candidates = list(dict.fromkeys(acronyms[:3] + [p for p in cap_phrases[:4]] + quoted[:2]))
    return [c for c in candidates if len(c) > 2][:4]


TEMPLATES = [
    "What is {term} and how is it used in {context}?",
    "How does {term} work according to this paper?",
    "What are the key contributions or findings related to {term}?",
    "Explain the role of {term} in the context of information retrieval.",
    "What problem does {term} solve?",
    "How is {term} evaluated or measured?",
    "What are the advantages of {term} compared to previous approaches?",
    "Describe the methodology behind {term}.",
]

FALLBACK_TEMPLATES = [
    "What is the main idea described in this passage?",
    "What method or technique is introduced in this text?",
    "What are the key findings or contributions mentioned here?",
]


def generate_queries(chunk_text: str, n: int = 3) -> list[str]:
    key_sent = extract_key_sentence(chunk_text)
    terms = extract_noun_phrases(chunk_text)
    context = "information retrieval"

    queries = []
    used_templates = set()

    for term in terms:
        if len(queries) >= n:
            break
        for tmpl in TEMPLATES:
            if len(queries) >= n:
                break
            if tmpl in used_templates:
                continue
            q = tmpl.format(term=term, context=context)
            if q not in queries:
                queries.append(q)
                used_templates.add(tmpl)

    # Fallback: sentence-based questions
    if len(queries) < n and key_sent:
        # Convert declarative sentence to question
        q = f"What does the following describe: {key_sent[:120]}...?"
        if q not in queries:
            queries.append(q)

    for tmpl in FALLBACK_TEMPLATES:
        if len(queries) >= n:
            break
        if tmpl not in queries:
            queries.append(tmpl)

    return queries[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=Path("./data/chunks/chunks.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("./data/queries/pairs.jsonl"))
    parser.add_argument("--n-queries", type=int, default=3)
    args = parser.parse_args()

    if not args.chunks.exists():
        sys.exit(f"Chunks file not found: {args.chunks}")

    with open(args.chunks, encoding="utf-8") as f:
        chunks = [json.loads(l) for l in f if l.strip()]

    print(f"Generating {args.n_queries} queries for each of {len(chunks)} chunks...")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for i, chunk in enumerate(chunks):
            text = chunk["text"]
            queries = generate_queries(text, args.n_queries)
            for q in queries:
                record = {"query": q, "positive": text, "positive_id": chunk["chunk_id"], "source": chunk.get("source", "")}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(chunks)} chunks processed...")

    print(f"Done. {written} query-passage pairs -> {args.output}")


if __name__ == "__main__":
    main()
