"""Simple retrieval system using TF-IDF as a stand-in for embeddings."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from corpus import DOCUMENTS
from chunker import chunk_corpus


class SimpleRetriever:
    """TF-IDF based retriever for demonstrating RAG retrieval mechanics."""

    def __init__(self, chunk_size: int = 128, overlap: int = 32):
        # TODO 1: keep chunk_size and overlap, and chunk the corpus with chunk_corpus()
        #         into self.chunks
        # TODO 2: create a TfidfVectorizer that drops English stop words, as self.vectorizer
        # TODO 3: fit it on the chunk texts and keep the matrix it returns as
        #         self.chunk_vectors: this is the index
        raise NotImplementedError("Module 7: implement SimpleRetriever - see the lab")

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """
        Retrieve the top-k chunks most similar to the query.

        Returns chunks with similarity scores attached.
        """
        # TODO 4: turn the query into a vector with the vectorizer fitted on the chunks
        #         (transform it, do not fit again)
        # TODO 5: compute the cosine similarity between the query vector and every chunk vector
        # TODO 6: take the indices of the k highest similarities, best first
        # TODO 7: return a copy of each of those chunks with its score added as
        #         similarity_score (a float)
        raise NotImplementedError("Module 7: implement SimpleRetriever - see the lab")


def print_results(query: str, results: list[dict]):
    """Print retrieval results in a readable format."""
    print(f"\nQuery: \"{query}\"")
    print(f"Top-{len(results)} results:")
    for i, r in enumerate(results):
        preview = r["text"][:100].replace("\n", " ")
        print(f"  [{i+1}] score={r['similarity_score']:.3f} | doc={r['doc_id']} | {preview}...")
    print()
