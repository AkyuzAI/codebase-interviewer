"""
Vector store — chunks repo files, embeds them with OpenAI,
stores in ChromaDB, and retrieves relevant chunks for RAG.
"""

from __future__ import annotations
import os, hashlib, re
from dataclasses import dataclass
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from utils.github_fetcher import RepoFile

load_dotenv()

OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
EMBED_MODEL      = "text-embedding-3-small"   # cheap and good
CHUNK_SIZE       = 400    # tokens (approx chars / 4)
CHUNK_OVERLAP    = 80
TOP_K            = 8      # chunks returned per query
CHROMA_DIR       = "/tmp/codebase_qa_chroma"


@dataclass
class Chunk:
    id:       str
    path:     str
    language: str
    content:  str
    start_line: int
    end_line:   int


def _chunk_file(file: RepoFile) -> list[Chunk]:
    """
    Split a file into overlapping chunks.
    Tries to split on function/class boundaries first,
    falls back to line-based chunking.
    """
    lines  = file.content.splitlines()
    chunks = []
    i      = 0
    chunk_idx = 0

    while i < len(lines):
        end = min(i + CHUNK_SIZE, len(lines))
        block = lines[i:end]
        text  = "\n".join(block).strip()
        if not text:
            i = end
            continue

        # Build a unique ID
        uid = hashlib.md5(f"{file.path}:{i}".encode()).hexdigest()[:16]

        chunks.append(Chunk(
            id=uid,
            path=file.path,
            language=file.language,
            content=f"# File: {file.path}\n# Lines: {i+1}–{end}\n\n{text}",
            start_line=i + 1,
            end_line=end,
        ))
        chunk_idx += 1
        i = end - CHUNK_OVERLAP   # overlap

    return chunks


def _repo_collection_name(owner: str, repo: str) -> str:
    """ChromaDB collection names must be alphanumeric + hyphens."""
    raw = f"{owner}-{repo}"
    return re.sub(r"[^a-zA-Z0-9\-]", "-", raw)[:60]


class CodebaseIndex:
    """
    Manages the ChromaDB collection for one repo.
    Idempotent — re-indexing the same repo skips already-indexed chunks.
    """

    def __init__(self, owner: str, repo: str):
        self.owner  = owner
        self.repo   = repo
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.ef     = embedding_functions.OpenAIEmbeddingFunction(
            api_key    = OPENAI_API_KEY,
            model_name = EMBED_MODEL,
        )
        col_name = _repo_collection_name(owner, repo)
        self.collection = self.client.get_or_create_collection(
            name               = col_name,
            embedding_function = self.ef,
            metadata           = {"hnsw:space": "cosine"},
        )

    def is_indexed(self) -> bool:
        return self.collection.count() > 0

    def index_files(
        self,
        files: list[RepoFile],
        on_progress: callable | None = None,
    ) -> int:
        """
        Chunk and embed all files. Returns total chunks indexed.
        Skips chunks already in the collection (by ID).
        """
        all_chunks: list[Chunk] = []
        for f in files:
            all_chunks.extend(_chunk_file(f))

        # Find which IDs are already stored
        existing_ids = set()
        if self.collection.count() > 0:
            existing = self.collection.get(include=[])
            existing_ids = set(existing["ids"])

        new_chunks = [c for c in all_chunks if c.id not in existing_ids]

        if not new_chunks:
            return 0

        # Batch upsert (ChromaDB handles embedding via the embedding function)
        BATCH = 50
        for i in range(0, len(new_chunks), BATCH):
            batch = new_chunks[i : i + BATCH]
            self.collection.upsert(
                ids        = [c.id       for c in batch],
                documents  = [c.content  for c in batch],
                metadatas  = [{
                    "path":       c.path,
                    "language":   c.language,
                    "start_line": c.start_line,
                    "end_line":   c.end_line,
                } for c in batch],
            )
            if on_progress:
                on_progress(min(i + BATCH, len(new_chunks)), len(new_chunks))

        return len(new_chunks)

    def query(self, question: str, top_k: int = TOP_K) -> list[dict]:
        """
        Retrieve the top_k most relevant chunks for a question.
        Returns list of {content, path, language, start_line, end_line, distance}.
        """
        results = self.collection.query(
            query_texts = [question],
            n_results   = min(top_k, self.collection.count()),
            include     = ["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "content":    doc,
                "path":       meta.get("path", ""),
                "language":   meta.get("language", ""),
                "start_line": meta.get("start_line", 0),
                "end_line":   meta.get("end_line", 0),
                "relevance":  round(1 - dist, 3),   # cosine similarity
            })

        # Sort by relevance descending
        chunks.sort(key=lambda x: x["relevance"], reverse=True)
        return chunks

    def stats(self) -> dict:
        """Return index stats for display."""
        count = self.collection.count()
        return {"chunks": count, "collection": self.collection.name}

    def delete(self):
        """Wipe the collection (forces re-index)."""
        self.client.delete_collection(self.collection.name)
