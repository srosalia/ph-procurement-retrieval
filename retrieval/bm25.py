"""BM25 page retriever matching the supplied baseline_bm25.py exactly."""
import math
import re
from collections import Counter
from typing import List, Tuple
from .corpus import PageRecord
from .limits import validate_top_k

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Okapi BM25 retriever over 1-based physical PDF pages (k1=1.5, b=0.75)."""

    def __init__(self, pages: List[PageRecord], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.df: Counter = Counter()

        for pg in pages:
            tokens = tokenize(pg.text)
            tf = Counter(tokens)
            self.docs.append((pg.source_id, pg.page, len(tokens), tf))
            for term in tf:
                self.df[term] += 1

        self.N = len(self.docs)
        self.avgdl = sum(d[2] for d in self.docs) / max(self.N, 1)

    def retrieve(self, query: str, top_k: int | None = None) -> List[Tuple[str, int, float]]:
        """Return ranked (source_id, page, score) tuples; full ranking if top_k is None."""
        validate_top_k(top_k)
        q_tokens = tokenize(query)
        scored = []
        for sid, page_num, dl, tf in self.docs:
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.df[term]
                idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scored.append((score, sid, page_num))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        if top_k is not None:
            scored = scored[:top_k]
        return [(sid, page_num, float(score)) for score, sid, page_num in scored]
