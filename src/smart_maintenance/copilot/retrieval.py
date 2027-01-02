"""Retrieval over the markdown maintenance manuals.

Each manual is split into one chunk per ``##`` section (text before the first section
becomes an ``Overview`` chunk). Chunks are indexed with TF-IDF so the copilot can ground
its answers in the relevant procedure, and cite it as ``[source#heading]``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DEFAULT_MANUALS_DIR = Path(__file__).resolve().parents[3] / "docs" / "manuals"
OVERVIEW_HEADING = "Overview"

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$")
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
_SKU_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b")


@dataclass(frozen=True)
class Chunk:
    """One heading section of a manual."""

    source: str
    heading: str
    text: str
    score: float = 0.0
    title: str = ""

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.heading}"


def split_markdown(source: str, markdown: str) -> list[Chunk]:
    """Split a markdown document into one chunk per ``##`` section."""
    title = Path(source).stem.replace("_", " ").title()
    sections: list[tuple[str, list[str]]] = [(OVERVIEW_HEADING, [])]
    for line in markdown.splitlines():
        title_match = _TITLE_RE.match(line)
        if title_match and not line.startswith("##"):
            title = title_match.group(1)
            continue
        section_match = _SECTION_RE.match(line)
        if section_match:
            sections.append((section_match.group(1), []))
            continue
        sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if text:
            chunks.append(Chunk(source=source, heading=heading, text=text, title=title))
    return chunks


def extract_skus(text: str) -> list[str]:
    """Return part SKUs such as ``HPC-BLADE`` mentioned in ``text``, in order."""
    seen: dict[str, None] = {}
    for sku in _SKU_RE.findall(text):
        seen.setdefault(sku, None)
    return list(seen)


class ManualIndex:
    """TF-IDF index over manual sections."""

    def __init__(self, chunks: Iterable[Chunk]):
        self.chunks: list[Chunk] = list(chunks)
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        if self.chunks:
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                sublinear_tf=True,
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b[\w-]+\b",
            )
            self._matrix = self._vectorizer.fit_transform(
                [self._index_text(chunk) for chunk in self.chunks]
            )

    @staticmethod
    def _index_text(chunk: Chunk) -> str:
        # The title is repeated in every chunk so section text inherits the topic.
        return f"{chunk.title}\n{chunk.heading}\n{chunk.text}"

    @classmethod
    def from_texts(cls, documents: Mapping[str, str]) -> ManualIndex:
        """Build an index from ``{source_name: markdown}``."""
        chunks: list[Chunk] = []
        for source, markdown in documents.items():
            chunks.extend(split_markdown(source, markdown))
        return cls(chunks)

    @classmethod
    def from_directory(cls, directory: str | Path | None = None) -> ManualIndex:
        """Load every ``*.md`` file in ``directory`` (default: ``docs/manuals``)."""
        path = Path(directory) if directory is not None else DEFAULT_MANUALS_DIR
        documents = {
            file.name: file.read_text(encoding="utf-8") for file in sorted(path.glob("*.md"))
        }
        return cls.from_texts(documents)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({chunk.source for chunk in self.chunks})

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[Chunk]:
        """Return the ``k`` most relevant sections for ``query``, best first."""
        if self._vectorizer is None or not query.strip() or k <= 0:
            return []
        query_vector = self._vectorizer.transform([query])
        scores = linear_kernel(query_vector, self._matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        results = []
        for i in ranked:
            if scores[i] <= min_score:
                break
            results.append(replace(self.chunks[i], score=float(scores[i])))
            if len(results) == k:
                break
        return results

    def section(self, source: str, heading: str) -> Chunk | None:
        """Look up a section by manual file name and heading (case-insensitive)."""
        for chunk in self.chunks:
            if chunk.source == source and chunk.heading.lower() == heading.lower():
                return chunk
        return None

    def sections(self, source: str) -> list[Chunk]:
        return [chunk for chunk in self.chunks if chunk.source == source]
