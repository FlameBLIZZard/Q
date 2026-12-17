"""Keyword search over a folder with BM25, written from scratch (no extra dependencies).

Files are split into overlapping passages of about 120 words, each remembering its file and starting
line (or page, for PDFs). BM25 scores a passage for a query by how often the query words appear in it,
how rare those words are across all passages, and how long the passage is.
"""

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".c",
    ".h",
    ".cpp",
    ".go",
    ".rs",
    ".html",
    ".css",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".sql",
    ".sh",
    ".ps1",
    ".csv",
    ".tex",
    ".pdf",
}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".pytest_cache"}
MAX_FILE_BYTES = 2_000_000
WORDS_PER_PASSAGE = 120
OVERLAP = 30

STOPWORDS = set(
    "a an and are as at be but by for from has have how i if in into is it its of on or that the "
    "their then there these this to was were what when where which who why will with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case words; snake_case and camelCase are split so `read_text` matches 'read text'."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS]


@dataclass
class Passage:
    path: Path
    where: str  # "line 12" or "page 3"
    text: str
    tokens: list[str] = field(repr=False)


def _file_units(path: Path) -> list[tuple[str, str]]:
    """(location, text) pieces of a file: pages for PDFs, lines for everything else."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return []
        try:
            return [(f"page {i}", p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages, 1)]
        except Exception:  # broken or encrypted PDF: skip it, don't stop the search
            return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        return []
    return [(f"line {i}", line) for i, line in enumerate(lines, 1)]


def passages_of(path: Path) -> list[Passage]:
    out: list[Passage] = []
    words: list[tuple[str, str]] = []  # (word, location it came from)
    for where, text in _file_units(path):
        words.extend((w, where) for w in text.split())
    step = WORDS_PER_PASSAGE - OVERLAP
    for start in range(0, max(len(words), 1), step):
        chunk = words[start : start + WORDS_PER_PASSAGE]
        if not chunk:
            break
        text = " ".join(w for w, _ in chunk)
        out.append(Passage(path, chunk[0][1], text, tokenize(text)))
        if start + WORDS_PER_PASSAGE >= len(words):
            break
    return out


def iter_files(root: Path):
    """Text files under root, skipping hidden folders (.git, .venv...), virtualenvs and build output.
    os.walk lets us prune a skipped folder without ever listing what is inside it."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".") and not (Path(dirpath, d) / "pyvenv.cfg").exists()
        )
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= MAX_FILE_BYTES:
                yield path


class BM25Index:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.tf = [Counter(p.tokens) for p in passages]
        self.lengths = [len(p.tokens) for p in passages]
        self.avg_len = sum(self.lengths) / max(len(passages), 1)
        df = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(passages)
        # BM25's idf, with +1 inside the log so it never goes negative for very common words
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_folder(cls, root: Path) -> "BM25Index":
        passages: list[Passage] = []
        for path in iter_files(root):
            passages.extend(passages_of(path))
        return cls(passages)

    def score(self, i: int, query: list[str]) -> float:
        tf, length = self.tf[i], self.lengths[i]
        s = 0.0
        for t in query:
            f = tf.get(t, 0)
            if f:
                s += (
                    self.idf[t]
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
                )
        return s

    def search(self, query: str, k: int = 5) -> list[tuple[float, Passage]]:
        q = tokenize(query)
        scored = [(self.score(i, q), p) for i, p in enumerate(self.passages)]
        scored = [sp for sp in scored if sp[0] > 0]
        scored.sort(key=lambda sp: -sp[0])
        return scored[:k]


def snippet(text: str, query: str, width: int = 220) -> str:
    """A window of the passage around the first query word, so results are readable."""
    terms = set(tokenize(query))
    words = text.split()
    hit = next((i for i, w in enumerate(words) if set(tokenize(w)) & terms), 0)
    start = max(0, hit - 12)
    out = " ".join(words[start:])
    if len(out) > width:
        out = out[:width].rsplit(" ", 1)[0] + " ..."
    return ("... " if start else "") + out
