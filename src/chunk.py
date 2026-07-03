"""Corpus chunker: semantic (LangChain SemanticChunker) or recursive strategies."""
import json
from pathlib import Path


class CorpusChunker:
    def __init__(self, strategy: str = "recursive", chunk_size: int = 400, overlap: int = 50):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._splitter = None
        self._init_splitter()

    def _init_splitter(self) -> None:
        if self.strategy == "semantic":
            try:
                from langchain_experimental.text_splitter import SemanticChunker
                from langchain_community.embeddings import HuggingFaceEmbeddings
                embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
                self._splitter = SemanticChunker(
                    embeddings=embeddings,
                    breakpoint_threshold_type="percentile",
                    breakpoint_threshold_amount=85,
                )
                return
            except ImportError:
                print("Warning: langchain-experimental not installed. Falling back to recursive.")
                self.strategy = "recursive"

        from langchain_text_splitters import RecursiveCharacterTextSplitter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size * 4,
            chunk_overlap=self.overlap * 4,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, sections: list[dict]) -> list[dict]:
        """Split sections into chunks. Returns list of chunk dicts."""
        chunks = []
        chunk_index = 0
        for section in sections:
            text = section.get("text", "")
            if not text.strip():
                continue
            source = section.get("source", "unknown")
            source_stem = Path(source).stem.replace(" ", "_") if source else "unknown"
            try:
                split_texts = self._splitter.split_text(text)
            except Exception as e:
                print(f"Chunker error on {source}: {e}")
                split_texts = [text]

            for split in split_texts:
                if len(split.split()) >= 15:
                    chunks.append({
                        "chunk_id": f"{source_stem}_{chunk_index}",
                        "text": split,
                        "source": source,
                        "page": section.get("page"),
                        "chunk_index": chunk_index,
                    })
                    chunk_index += 1
        return chunks


def build_chunk_store(
    sections: list[dict] | Path,
    output_path: Path,
    strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[dict]:
    """Build chunk store from sections list or JSONL path. Returns chunks list."""
    if isinstance(sections, Path):
        with open(sections, encoding="utf-8") as f:
            sections = [json.loads(line) for line in f if line.strip()]

    chunker = CorpusChunker(strategy=strategy, chunk_size=chunk_size, overlap=overlap)
    chunks = chunker.chunk(sections)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Produced {len(chunks)} chunks → {output_path}")
    return chunks
