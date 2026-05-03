from collections import Counter

from fedrunbook.demo_data import CLIENTS, INTENT_META, build_ticket_corpus, get_client_docs


def test_synthetic_corpus_has_expected_clients_and_balanced_intents():
    corpus = build_ticket_corpus(seed=11)

    assert set(corpus) == set(CLIENTS)
    assert set(INTENT_META) == {"network", "restart", "identity", "storage", "compute"}

    for client_id, rows in corpus.items():
        assert len(rows) == 50
        assert Counter(row["label"] for row in rows) == {intent: 10 for intent in INTENT_META}
        assert all(row["client_id"] == client_id for row in rows)
        assert len(get_client_docs(client_id)) == 5
