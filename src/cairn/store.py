"""SQLite store: chunks, an FTS5 index, and one dense matrix per embedder."""
from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .textutil import chunk_text

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
    id INTEGER PRIMARY KEY,
    ref TEXT NOT NULL UNIQUE,      -- "<file>#<chunk number>"
    doc TEXT NOT NULL,             -- file name, the unit the catalog works on
    title TEXT NOT NULL,
    pos INTEGER NOT NULL,
    text TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    body, content='', tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS vectors(
    id INTEGER NOT NULL, channel TEXT NOT NULL, hash TEXT NOT NULL, vec BLOB NOT NULL,
    PRIMARY KEY(id, channel));
"""


@dataclass(frozen=True)
class Chunk:
    id: int
    ref: str
    doc: str
    title: str
    pos: int
    text: str

    @property
    def indexed_text(self) -> str:
        """What the channels see: the chunk plus its file title line.

        In the private benchmark, indexing the title line with the chunk raised the
        correct-chunk-in-top-10 count from 144 to 158 of 240 (BM25 + dense, no
        reranker; see docs/measurements.md)."""
        return f"{self.title}\n{self.text}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        # check_same_thread=False: the resident service runs every query in one worker
        # thread behind a lock, so the connection is never used concurrently.
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # -- writing ---------------------------------------------------------------------------
    def add_document(self, name: str, text: str, max_chars: int = 700) -> int:
        """Index one document; returns the number of chunks. Re-adding replaces it."""
        first = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), name)
        self.remove_document(name)
        n = 0
        for pos, piece in enumerate(chunk_text(text, max_chars)):
            ref = f"{name}#{pos}"
            digest = sha(piece)
            cur = self.db.execute(
                "INSERT INTO docs(ref, doc, title, pos, text, hash) VALUES (?,?,?,?,?,?)",
                (ref, name, first, pos, piece, digest))
            self.db.execute("INSERT INTO fts(rowid, body) VALUES (?, ?)",
                            (cur.lastrowid, f"{first}\n{piece}"))
            n += 1
        self.db.commit()
        return n

    def remove_document(self, name: str) -> None:
        for row in self.db.execute("SELECT id, title, text FROM docs WHERE doc=?", (name,)).fetchall():
            # contentless FTS tables need the original text to delete a row
            self.db.execute("INSERT INTO fts(fts, rowid, body) VALUES('delete', ?, ?)",
                            (row["id"], f"{row['title']}\n{row['text']}"))
            self.db.execute("DELETE FROM vectors WHERE id=?", (row["id"],))
        self.db.execute("DELETE FROM docs WHERE doc=?", (name,))
        self.db.commit()

    def add_directory(self, root: str | Path, pattern: str = "*.md") -> int:
        root = Path(root)
        total = 0
        for path in sorted(root.rglob(pattern)):
            total += self.add_document(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
        return total

    def embed_all(self, channel: str, embedder, batch: int = 32) -> int:
        """Compute vectors for every chunk that has no current vector in this channel."""
        rows = self.db.execute(
            "SELECT d.id, d.title, d.text, d.hash FROM docs d LEFT JOIN vectors v "
            "ON v.id=d.id AND v.channel=? AND v.hash=d.hash WHERE v.id IS NULL", (channel,)).fetchall()
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            mat = embedder.encode([f"{r['title']}\n{r['text']}" for r in part], query=False)
            for r, vec in zip(part, np.asarray(mat, dtype="<f4")):
                self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
                                (r["id"], channel, r["hash"], vec.tobytes()))
        self.db.commit()
        return len(rows)

    # -- reading ---------------------------------------------------------------------------
    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM docs").fetchone()[0]

    def get(self, ids: Sequence[int]) -> list[Chunk]:
        out = []
        for i in ids:
            r = self.db.execute("SELECT * FROM docs WHERE id=?", (i,)).fetchone()
            if r:
                out.append(Chunk(r["id"], r["ref"], r["doc"], r["title"], r["pos"], r["text"]))
        return out

    def matrix(self, channel: str) -> tuple[list[int], np.ndarray]:
        """Current vectors of a channel (rows whose hash still matches the chunk)."""
        rows = self.db.execute(
            "SELECT v.id, v.vec FROM vectors v JOIN docs d ON d.id=v.id AND d.hash=v.hash "
            "WHERE v.channel=? ORDER BY v.id", (channel,)).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype="<f4")
        ids = [r["id"] for r in rows]
        return ids, np.frombuffer(b"".join(r["vec"] for r in rows), dtype="<f4").reshape(len(rows), -1)

    def titles(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT DISTINCT doc, title FROM docs").fetchall()

    def chunks_of(self, doc: str) -> list[int]:
        return [r["id"] for r in self.db.execute("SELECT id FROM docs WHERE doc=? ORDER BY pos", (doc,))]

    def fts(self, match: str, k: int) -> list[int]:
        rows = self.db.execute(
            "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (match, k)).fetchall()
        return [r[0] for r in rows]


def all_chunks(store: Store) -> Iterable[Chunk]:
    return store.get([r[0] for r in store.db.execute("SELECT id FROM docs ORDER BY id")])
