"""Text cleaning utilities: encoding fix, whitespace normalization, deduplication."""
import re
import hashlib
from ftfy import fix_text


def clean_text(text: str) -> str:
    text = fix_text(text)
    text = re.sub(r'[^\S\r\n]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.replace('…', '...')
    text = re.sub(r'\.{4,}', '...', text)
    return text.strip()


def is_garbage(text: str, min_words: int = 10, min_alpha_ratio: float = 0.6) -> bool:
    words = text.split()
    if len(words) < min_words:
        return True
    alpha_chars = sum(c.isalpha() for c in text)
    if len(text) > 0 and alpha_chars / len(text) < min_alpha_ratio:
        return True
    return False


def deduplicate_sections(sections: list[dict]) -> list[dict]:
    seen: set[str] = set()
    result = []
    for s in sections:
        h = hashlib.md5(s["text"].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            result.append(s)
    return result
