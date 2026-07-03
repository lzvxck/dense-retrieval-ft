"""BGE Reranker v2-m3 wrapper for production reranking."""
from dataclasses import dataclass


@dataclass
class RankedResult:
    doc_id: str
    text: str
    score: float


class ProductionReranker:
    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
        device: str = "cuda",
    ):
        from FlagEmbedding import FlagReranker
        self._reranker = FlagReranker(model_name_or_path, use_fp16=use_fp16)
        self.model_name_or_path = model_name_or_path

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_n: int = 10,
        text_field: str = "text",
        id_field: str = "id",
    ) -> list[RankedResult]:
        """
        candidates: list of dicts with at least {id_field: str, text_field: str}
        Returns top_n RankedResult sorted by score descending.
        """
        if not candidates:
            return []

        pairs = [[query, c[text_field]] for c in candidates]
        scores = self._reranker.compute_score(pairs, normalize=True)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            RankedResult(doc_id=c[id_field], text=c[text_field], score=float(s))
            for c, s in ranked[:top_n]
        ]

    def compute_scores(self, query: str, texts: list[str]) -> list[float]:
        pairs = [[query, t] for t in texts]
        return self._reranker.compute_score(pairs, normalize=True)
