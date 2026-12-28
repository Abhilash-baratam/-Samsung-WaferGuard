from pathlib import Path

from tests.test_week3 import TinyEncoder, TinyFab, TinyVision, case
from waferguard.agent.gates import verify_dossier
from waferguard.agent.graph import build_graph
from waferguard.agent.state import Case, Hypothesis, VisionOutput
from waferguard.evaluation.agent_eval_ranked import add_triage_clauses
from waferguard.rag.chunker import chunk_documents
from waferguard.rag.corpus import make_corpus
from waferguard.rag.index import HybridIndex


def test_ranker_cannot_override_falsification(tmp_path: Path) -> None:
    docs, _ = make_corpus()
    index = HybridIndex(chunk_documents(docs), TinyEncoder())
    add_triage_clauses(index, tmp_path)

    def prefer_refuted(
        _: Case, __: VisionOutput, hs: list[Hypothesis]
    ) -> list[Hypothesis]:
        return [
            h.model_copy(update={"score": 0.99 if h.chamber_id == "ETCH-1" else 0.01})
            for h in hs
        ]

    graph = build_graph(TinyVision(), TinyFab(), index, ranker=prefer_refuted)
    result = graph.invoke({"case": case()})
    dossier = result["dossier"]
    assert dossier.root_cause_chamber == "ETCH-7"
    assert dossier.ranked_hypotheses[-6].status == "FALSIFIED"
    assert verify_dossier(dossier)
    assert dossier.gates["falsification"]
    assert dossier.loops == 2
