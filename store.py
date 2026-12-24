"""Splits documents into chunks, saves them in a vector database, and searches them."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from llm import LLMError, embed

PROJECT = Path(__file__).parent
DOCS_FOLDER = PROJECT / "docs"
DB_FOLDER = PROJECT / "chroma_db"
COLLECTION = "docs"
MAX_CHARS = 500


@dataclass
class Chunk:
    source: str   # file name, e.g. "returns.md"
    section: str  # heading, e.g. "Return window"
    text: str

    @property
    def label(self) -> str:
        return f"{self.source} > {self.section}"


@dataclass
class Match:
    chunk: Chunk
    score: float  # cosine similarity, higher is closer


def split_long_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Group paragraphs into pieces of up to max_chars. Never cuts a paragraph in half."""
    pieces = []
    current = ""
    for paragraph in text.split("\n\n"):
        if current and len(current) + len(paragraph) > max_chars:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(path: Path) -> list[Chunk]:
    """Split a file at its "## " headings, then split any section that is too long."""
    intro, *sections = path.read_text(encoding="utf-8").split("\n## ")
    title, _, intro_body = intro.strip().removeprefix("# ").partition("\n")

    parts = [("Introduction", intro_body)]
    for section in sections:
        heading, _, body = section.partition("\n")
        parts.append((heading.strip(), body))

    chunks = []
    for heading, body in parts:
        for piece in split_long_text(body.strip()):
            # Put the headings back, so each chunk makes sense on its own.
            text = f"{title} > {heading}\n{piece}"
            chunks.append(Chunk(source=path.name, section=heading, text=text))
    return chunks


def open_database():
    """Open the database folder, creating it the first time."""
    return chromadb.PersistentClient(
        path=str(DB_FOLDER), settings=Settings(anonymized_telemetry=False)
    )


def build_index() -> int:
    """Read every document and save its chunks. Returns the number of chunks.

    It starts from empty each time, so edited or deleted text can't linger.
    """
    chunks = [c for path in sorted(DOCS_FOLDER.glob("*.md")) for c in chunk_markdown(path)]
    if not chunks:
        raise FileNotFoundError(f"No .md files with text in {DOCS_FOLDER}")
    vectors = embed([c.text for c in chunks], kind="document")

    database = open_database()
    if COLLECTION in [c.name for c in database.list_collections()]:
        database.delete_collection(COLLECTION)
    collection = database.create_collection(
        COLLECTION,
        embedding_function=None,  # we make the embeddings ourselves
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[f"{c.source}-{number}" for number, c in enumerate(chunks)],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source, "section": c.section} for c in chunks],
    )
    return len(chunks)


def _saved_chunks():
    """The saved collection, with a clear error if the index was never built."""
    database = open_database()
    if COLLECTION not in [c.name for c in database.list_collections()]:
        raise LLMError("No index yet. Build it with: .venv/bin/python ask.py --index")
    return database.get_collection(COLLECTION, embedding_function=None)


def all_chunks() -> list[Chunk]:
    """Every saved chunk, for searches that don't use vectors."""
    saved = _saved_chunks().get(include=["documents", "metadatas"])
    return [
        Chunk(meta["source"], meta["section"], text)
        for text, meta in zip(saved["documents"], saved["metadatas"])
    ]


def search(question: str, *, top_k: int = 3, source: str | None = None) -> list[Match]:
    """Find the chunks closest in meaning. Pass source to search one file only."""
    result = _saved_chunks().query(
        query_embeddings=embed([question], kind="query"),
        n_results=top_k,
        where={"source": source} if source else None,
    )
    # Chroma answers a list of questions at once. We asked one, so take item [0].
    rows = zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [
        Match(Chunk(meta["source"], meta["section"], text), score=1 - distance)
        for text, meta, distance in rows
    ]
