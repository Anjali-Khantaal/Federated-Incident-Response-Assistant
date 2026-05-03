from fedrunbook.demo_data import get_client_docs
from fedrunbook.retrieval import LocalTfidfRetriever


def test_retriever_prefers_client_specific_runbook():
    retriever = LocalTfidfRetriever(get_client_docs("grid_platform"))

    results = retriever.search("htcondor analysis jobs pending pilot worker drained", top_k=2)

    assert results[0]["title"] == "HTCondor Pending Job Triage"
    assert results[0]["score"] > 0
    assert len(results) == 2
