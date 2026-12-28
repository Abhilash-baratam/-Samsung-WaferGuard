"""Section-level chunks from the explicitly synthetic training corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    section_id: str
    heading: str
    text: str
    signatures: list[str]
    sensors: list[str]
    actions: list[str]


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    doc_id: str
    doc_type: Literal["SOP", "8D"]
    module: str
    title: str
    sections: list[Section] = Field(min_length=1)
    related_8d: list[str] = Field(default_factory=list)
    synthetic: Literal[True] = True


class Chunk(Section):
    doc_id: str
    doc_type: Literal["SOP", "8D"]
    module: str
    title: str
    synthetic: Literal[True] = True

    def embedding_text(self) -> str:
        return " ".join(
            [
                self.title,
                self.heading,
                self.text,
                self.module,
                *self.signatures,
                *self.sensors,
            ]
        )


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    result = [
        Chunk(
            **section.model_dump(),
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            module=doc.module,
            title=doc.title,
        )
        for doc in documents
        for section in doc.sections
    ]
    if len({chunk.section_id for chunk in result}) != len(result):
        raise ValueError("Duplicate corpus section IDs")
    if not result:
        raise ValueError("Empty SOP corpus")
    return result


def read_corpus(path: Path) -> list[Document]:
    return [
        Document.model_validate(row)
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]
