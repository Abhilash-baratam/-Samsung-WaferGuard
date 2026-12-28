from __future__ import annotations

from waferguard.rag.index import HybridIndex, RagInput, RagOutput


def retrieve_fab_sop_and_8d_rag(index: HybridIndex, request: RagInput) -> RagOutput:
    return index.search(request)
