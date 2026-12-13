from collections import Counter
import math
from pathlib import Path
import re
import sys

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with",
    "be", "if", "at", "by", "from",
}


# AI-assisted (Gemini), checked by me
def tokenize(text: str) -> list[str]:
    """Lowercase text, extract alphanumeric words, and remove STOPWORDS."""
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    return [word for word in words if word not in STOPWORDS]


# AI-assisted (Gemini), checked by me
def load_chunks(docs_dir: str = "docs") -> list[dict]:
    """Read .md files in sorted order, split at blank lines, and return chunk dicts."""
    chunks: list[dict] = []
    for path in sorted(Path(docs_dir).glob("*.md"), key=lambda p: p.name):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        blocks = re.split(r"\n\s*\n", text)

        chunk_num = 0
        for block in blocks:
            cleaned = block.strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            chunk_num += 1
            chunks.append({
                "id": f"{path.name}#{chunk_num}",
                "source": path.name,
                "text": cleaned,
            })
    return chunks


# AI-assisted (Gemini), checked by me
class PolicySearch:
    """BM25 search over chunked Markdown policy documents."""

    def __init__(self, docs_dir: str = "docs") -> None:
        self.chunks = load_chunks(docs_dir)
        self.k1 = 1.5
        self.b = 0.75

        self._chunk_tfs: list[Counter[str]] = []
        self._dls: list[int] = []
        self._df: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(chunk["text"])
            tf = Counter(tokens)
            self._chunk_tfs.append(tf)
            self._dls.append(len(tokens))
            for word in tf:
                self._df[word] += 1

        self._n = len(self.chunks)
        self._avgdl = (sum(self._dls) / self._n) if self._n > 0 else 0.0

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return up to k chunks ranked by BM25 score (rounded to 3 decimals)."""
        if k <= 0 or self._n == 0 or self._avgdl == 0:
            return []

        query_terms = set(tokenize(query))
        if not query_terms:
            return []

        results: list[dict] = []
        for idx, chunk in enumerate(self.chunks):
            tf_map = self._chunk_tfs[idx]
            dl = self._dls[idx]
            score = 0.0

            for w in query_terms:
                tf = tf_map.get(w, 0)
                if tf == 0:
                    continue
                df = self._df[w]
                idf = math.log(1 + (self._n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                score += idf * tf * (self.k1 + 1) / denom

            rounded = round(score, 3)
            if rounded > 0:
                results.append({
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "score": rounded,
                })

        results.sort(key=lambda item: (-item["score"], item["id"]))
        return results[:k]


# AI-assisted (Gemini), checked by me
def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python rag.py \"<question>\"."""
    args = sys.argv[1:] if argv is None else list(argv)
    query = " ".join(args).strip()
    if not query:
        print('Usage: python rag.py "<question>"', file=sys.stderr)
        return 1

    results = PolicySearch().search(query)
    for item in results:
        snippet = item["text"][:70].replace("\n", " ")
        print(f"{item['score']:.3f} {item['id']} {snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
