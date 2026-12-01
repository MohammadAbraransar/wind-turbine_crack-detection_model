"""Hybrid BM25 + TF-IDF dense/lexical retriever with metadata and relevance thresholding."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with", "vs",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class KnowledgeChunk:
    doc_id: str
    title: str
    section: str
    chunk_id: str
    source_path: str
    content: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def chunk_markdown_document(path: Path, chunk_size_words: int = 130, overlap_words: int = 25) -> List[KnowledgeChunk]:
    """Split a markdown document by headings and word windows while preserving citations."""
    text = path.read_text(encoding="utf-8")
    doc_id = path.stem
    lines = text.splitlines()
    title = doc_id.replace("_", " ").title()
    current_section = "Overview"
    section_buffers: List[tuple[str, str]] = []
    buf: List[str] = []

    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if buf:
                section_buffers.append((current_section, "\n".join(buf).strip()))
                buf = []
            current_section = line[3:].strip()
        else:
            buf.append(line)
    if buf:
        section_buffers.append((current_section, "\n".join(buf).strip()))

    chunks: List[KnowledgeChunk] = []
    seq = 1
    for sec_name, sec_text in section_buffers:
        if not sec_text:
            continue
        words = sec_text.split()
        if len(words) <= chunk_size_words:
            chunks.append(
                KnowledgeChunk(
                    doc_id=doc_id,
                    title=title,
                    section=sec_name,
                    chunk_id=f"{doc_id}#c{seq}",
                    source_path=str(path),
                    content=sec_text,
                )
            )
            seq += 1
        else:
            step = max(1, chunk_size_words - overlap_words)
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + chunk_size_words])
                if not part.strip():
                    continue
                chunks.append(
                    KnowledgeChunk(
                        doc_id=doc_id,
                        title=title,
                        section=sec_name,
                        chunk_id=f"{doc_id}#c{seq}",
                        source_path=str(path),
                        content=part,
                    )
                )
                seq += 1
                if start + chunk_size_words >= len(words):
                    break
    return chunks


class HybridKnowledgeRetriever:
    """Combines BM25Okapi lexical matching and TF-IDF cosine similarity."""

    def __init__(self, chunks: List[KnowledgeChunk]) -> None:
        self.chunks = chunks
        self._tokenized = [_tokenize(f"{c.title} {c.section} {c.content}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._tfidf_matrix = (
            self._vectorizer.fit_transform([f"{c.title} {c.section} {c.content}" for c in chunks])
            if chunks
            else None
        )

    @classmethod
    def from_directories(cls, dirs: List[Path]) -> "HybridKnowledgeRetriever":
        chunks: List[KnowledgeChunk] = []
        for d in dirs:
            d = Path(d)
            if not d.exists():
                continue
            for p in sorted(d.rglob("*.md")):
                chunks.extend(chunk_markdown_document(p))
        return cls(chunks)

    def save_index(self, out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        index_path = out_dir / "kb_chunks.json"
        index_path.write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        return index_path

    def search(self, query: str, top_k: int = 5, min_score: float = 0.15) -> List[Dict[str, Any]]:
        if not self.chunks or self._bm25 is None or self._tfidf_matrix is None:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        bm25_raw = np.array(self._bm25.get_scores(q_tokens), dtype=np.float64)
        bm25_max = float(bm25_raw.max()) if bm25_raw.size and bm25_raw.max() > 0 else 1.0
        bm25_norm = bm25_raw / max(bm25_max, 1.5)

        q_vec = self._vectorizer.transform([query])
        cos_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()

        # Hybrid score: 50% normalized BM25 + 50% TF-IDF cosine similarity
        # Require actual TF-IDF semantic/lexical overlap so unrelated queries are rejected cleanly
        hybrid = 0.5 * bm25_norm + 0.5 * cos_scores
        valid_mask = (bm25_raw > 0.25) & (cos_scores > 0.04)

        ranked_indices = np.argsort(-hybrid)
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            if not valid_mask[idx]:
                continue
            score = float(hybrid[idx])
            if score < min_score:
                continue
            c = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "section": c.section,
                    "score": round(score, 4),
                    "cosine_score": round(float(cos_scores[idx]), 4),
                    "bm25_raw": round(float(bm25_raw[idx]), 4),
                    "content": c.content,
                }
            )
            if len(results) >= top_k:
                break
        return results
