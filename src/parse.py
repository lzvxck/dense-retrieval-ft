"""Document parser: PDF via Docling (or PyMuPDF fallback), DOCX/HTML/MD/TXT via Unstructured."""
import json
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".html", ".htm", ".md", ".txt"}


class DocumentParser:
    def __init__(self, use_docling: bool = True):
        self.use_docling = use_docling
        self._converter = None
        if use_docling:
            try:
                from docling.document_converter import DocumentConverter
                self._converter = DocumentConverter()
            except ImportError:
                print("Warning: docling not installed. Falling back to PyMuPDF for PDFs.")
                self.use_docling = False

    def parse(self, file_path: Path) -> list[dict]:
        """Return list of {text, source, page, type} dicts per logical section."""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        elif suffix in {".docx", ".html", ".htm", ".md", ".txt"}:
            return self._parse_unstructured(file_path)
        else:
            raise ValueError(f"Unsupported format: {suffix}")

    def _parse_pdf(self, path: Path) -> list[dict]:
        if self.use_docling and self._converter is not None:
            result = self._converter.convert(str(path))
            doc = result.document
            sections = []
            for element in doc.iterate_items():
                text = element.text if hasattr(element, "text") else ""
                if text.strip():
                    sections.append({
                        "text": text.strip(),
                        "source": path.as_posix(),
                        "page": getattr(element, "page_no", None),
                        "type": type(element).__name__,
                    })
            return sections
        else:
            try:
                import fitz
                doc = fitz.open(str(path))
                sections = []
                for page_num, page in enumerate(doc):
                    text = page.get_text("text")
                    if text.strip():
                        sections.append({
                            "text": text.strip(),
                            "source": path.as_posix(),
                            "page": page_num + 1,
                            "type": "page",
                        })
                return sections
            except ImportError:
                raise ImportError(
                    "Neither docling nor pymupdf is installed. Run: pip install pymupdf"
                )

    def _parse_unstructured(self, path: Path) -> list[dict]:
        try:
            from unstructured.partition.auto import partition
            elements = partition(filename=str(path))
            sections = []
            for el in elements:
                text = str(el)
                if text.strip() and len(text) > 20:
                    sections.append({
                        "text": text.strip(),
                        "source": path.as_posix(),
                        "type": type(el).__name__,
                    })
            return sections
        except ImportError:
            text = path.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                return [{"text": text.strip(), "source": path.as_posix(), "type": "text"}]
            return []


def parse_corpus(doc_dir: Path, output_file: Path) -> int:
    """Parse all supported documents in doc_dir, write sections as JSONL. Returns section count."""
    parser = DocumentParser(use_docling=True)
    count = 0
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for doc_path in sorted(doc_dir.rglob("*")):
            if doc_path.suffix.lower() in SUPPORTED_SUFFIXES:
                try:
                    sections = parser.parse(doc_path)
                    for section in sections:
                        f.write(json.dumps(section, ensure_ascii=False) + "\n")
                        count += 1
                except Exception as e:
                    print(f"Failed to parse {doc_path}: {e}")
    print(f"Parsed {count} sections from {doc_dir} → {output_file}")
    return count
