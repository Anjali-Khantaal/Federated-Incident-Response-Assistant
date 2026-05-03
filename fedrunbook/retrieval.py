from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from fedrunbook.demo_data import get_client_docs


class LocalTfidfRetriever:
    def __init__(self, docs: List[Dict[str, str]]) -> None:
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(
            [f"{doc['title']}\n{doc['content']}" for doc in docs]
        )

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        if not np.any(scores):
            indices = list(range(min(top_k, len(self.docs))))
        else:
            indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in indices:
            doc = self.docs[int(idx)]
            results.append(
                {
                    "title": doc["title"],
                    "content": doc["content"],
                    "score": float(scores[int(idx)]),
                    "excerpt": doc["content"][:240] + ("..." if len(doc["content"]) > 240 else ""),
                }
            )
        return results


@lru_cache(maxsize=8)
def get_retriever(client_id: str) -> LocalTfidfRetriever:
    return LocalTfidfRetriever(get_client_docs(client_id))
