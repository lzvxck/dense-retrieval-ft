"""Synthetic query generation via Anthropic API with round-trip quality filtering."""
import json
import re
from pathlib import Path

QUERY_GENERATION_PROMPT = """You are generating search queries for a retrieval system.
Given the following document passage, generate {n_queries} diverse search queries that a user might type to find this passage.

Requirements:
- Generate queries that range from short keywords to complete natural-language questions
- Include at least one multi-word keyword query (3-5 words)
- Include at least one complete natural question
- Include at least one domain-specific technical query
- Do NOT copy sentences verbatim from the passage
- Queries should be answerable from the passage content
- Vary the perspective: some from a novice, some from an expert

Passage:
{passage}

Return ONLY a JSON array of strings, no other text:
["query 1", "query 2", ...]"""


class QueryGenerator:
    def __init__(self, model_name: str = "claude-sonnet-4-6", n_queries: int = 3):
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model_name = model_name
        self.n_queries = n_queries
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer("BAAI/bge-m3")
        return self._encoder

    def generate(self, chunk: dict) -> list[str]:
        prompt = QUERY_GENERATION_PROMPT.format(
            n_queries=self.n_queries,
            passage=chunk["text"][:2000],
        )
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        try:
            queries = json.loads(raw)
            if isinstance(queries, list):
                return [q for q in queries if isinstance(q, str) and len(q.strip()) > 5]
        except Exception:
            pass
        return re.findall(r'"([^"]{10,})"', raw)

    def filter_queries(self, queries: list[str], chunk_text: str) -> list[str]:
        if not queries:
            return []
        queries = [q for q in queries if len(q.split()) >= 3]
        if not queries:
            return []

        from sentence_transformers import util
        encoder = self._get_encoder()
        chunk_emb = encoder.encode(chunk_text, normalize_embeddings=True)
        query_embs = encoder.encode(queries, normalize_embeddings=True)
        sims = util.cos_sim(query_embs, chunk_emb).squeeze(-1).tolist()
        if isinstance(sims, float):
            sims = [sims]

        filtered = [(q, s) for q, s in zip(queries, sims) if s > 0.3]
        if not filtered:
            return []

        final = [filtered[0][0]]
        final_embs = [encoder.encode(filtered[0][0], normalize_embeddings=True)]

        for q, _ in filtered[1:]:
            q_emb = encoder.encode(q, normalize_embeddings=True)
            max_sim = max(util.cos_sim([q_emb], final_embs).max().item(), 0.0)
            if max_sim < 0.85:
                final.append(q)
                final_embs.append(q_emb)

        return final


def generate_query_dataset(
    chunks: list[dict] | Path,
    output_path: Path,
    n_queries_per_chunk: int = 3,
    model: str = "claude-sonnet-4-6",
) -> list[dict]:
    """Generate synthetic query-passage pairs. Reads chunks from list or JSONL path."""
    if isinstance(chunks, Path):
        with open(chunks, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]

    generator = QueryGenerator(model_name=model, n_queries=n_queries_per_chunk)
    pairs: list[dict] = []

    for i, chunk in enumerate(chunks):
        try:
            queries = generator.generate(chunk)
            queries = generator.filter_queries(queries, chunk["text"])
            for query in queries:
                pairs.append({
                    "query": query,
                    "positive": chunk["text"],
                    "positive_id": chunk["chunk_id"],
                    "source": chunk.get("source"),
                })
        except Exception as e:
            print(f"Error on chunk {i} ({chunk.get('chunk_id', '?')}): {e}")

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(chunks)} chunks processed, {len(pairs)} pairs generated")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"Generated {len(pairs)} query-passage pairs from {len(chunks)} chunks → {output_path}")
    return pairs
