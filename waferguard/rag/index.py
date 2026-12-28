"""FAISS cosine similarity plus BM25; explicit metadata filtering."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from waferguard.rag.chunker import Chunk

Array = NDArray[np.float32]


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> Array: ...


class MiniLMEncoder:
    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        SentenceTransformer = import_module("sentence_transformers").SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> Array:
        return np.asarray(
            self.model.encode(texts, batch_size=32, show_progress_bar=False),
            dtype=np.float32,
        )


def normalise(values: Array) -> Array:
    values = np.ascontiguousarray(values, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (norm == 0).any():
        raise ValueError("Invalid embedding values")
    return np.asarray(values / norm, dtype=np.float32)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class RagInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
    module: str | None = None
    signature: str | None = None
    k: int = Field(default=4, ge=1, le=20)


class Hit(BaseModel):
    doc_id: str
    parent_doc_id: str
    score: float
    text: str
    module: str
    signatures: list[str]
    actions: list[str]
    synthetic: bool = True


class RagOutput(BaseModel):
    hits: list[Hit]


class HybridIndex:
    def __init__(
        self, chunks: list[Chunk], encoder: Encoder, cache: Path | None = None
    ) -> None:
        faiss = import_module("faiss")
        BM25Okapi = import_module("rank_bm25").BM25Okapi

        self.chunks = chunks
        self.encoder = encoder
        self.by_id = {c.section_id: c for c in chunks}
        texts = [c.embedding_text() for c in chunks]
        self.bm25 = BM25Okapi([tokens(t) for t in texts])
        # Cache includes corpus text and encoder type. Production always uses MiniLM.
        fingerprint = hashlib.sha256(
            json.dumps(
                [type(encoder).__name__, [c.model_dump() for c in chunks]],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        index_file = cache / "sections.faiss" if cache else None
        meta_file = cache / "manifest.json" if cache else None
        if (
            index_file
            and meta_file
            and index_file.is_file()
            and meta_file.is_file()
            and (
                json.loads(meta_file.read_text(encoding="utf-8")).get("fingerprint")
                == fingerprint
            )
        ):
            self.index = faiss.read_index(str(index_file))
            if self.index.ntotal != len(chunks):
                raise ValueError("FAISS cache row mismatch")
        else:
            matrix = normalise(encoder.encode(texts))
            self.index = faiss.IndexFlatIP(matrix.shape[1])
            self.index.add(matrix)
            if index_file and meta_file and cache:
                cache.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.index, str(index_file))
                meta_file.write_text(
                    json.dumps(
                        {
                            "fingerprint": fingerprint,
                            "sections": len(chunks),
                            "ids": [c.section_id for c in chunks],
                            "encoder": type(encoder).__name__,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    def search(self, request: RagInput) -> RagOutput:
        ids = [
            i
            for i, c in enumerate(self.chunks)
            if (request.module is None or c.module == request.module)
            and (
                request.signature in (None, "Unknown", "none")
                or request.signature in c.signatures
            )
        ]
        if not ids:
            return RagOutput(hits=[])
        query_vector = normalise(self.encoder.encode([request.query]))
        dense, order = self.index.search(query_vector, len(self.chunks))
        dense_scores = {
            int(i): float(s) for i, s in zip(order[0], dense[0], strict=True)
        }
        lexical: Any = self.bm25.get_scores(tokens(request.query))
        # Reciprocal rank fusion among eligible chunks only.
        dense_rank = {
            i: n
            for n, i in enumerate(sorted(ids, key=lambda j: (-dense_scores[j], j)), 1)
        }
        sparse_rank = {
            i: n
            for n, i in enumerate(sorted(ids, key=lambda j: (-float(lexical[j]), j)), 1)
        }
        scores = {
            i: 0.5 / (10 + dense_rank[i]) + 0.5 / (10 + sparse_rank[i]) for i in ids
        }
        ranked = sorted(ids, key=lambda j: (-scores[j], j))[: request.k]
        return RagOutput(
            hits=[
                Hit(
                    doc_id=c.section_id,
                    parent_doc_id=c.doc_id,
                    score=scores[i],
                    text=c.text,
                    module=c.module,
                    signatures=c.signatures,
                    actions=c.actions,
                )
                for i in ranked
                for c in [self.chunks[i]]
            ]
        )
