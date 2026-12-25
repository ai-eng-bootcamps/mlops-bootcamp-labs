"""Simulate the most dangerous RAG failure: embedding model version drift."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import DOCUMENTS
from chunker import chunk_corpus


def simulate_version_drift():
    """
    Simulate what happens when the indexing pipeline uses a different
    'model' (feature set) than the query pipeline.

    In production this happens when:
    - The embedding model is updated in the query pipeline but the index
      was built with the old model
    - The indexing pipeline is re-run with a new model version but the
      query pipeline still uses the old version
    """
    chunks = chunk_corpus(DOCUMENTS, chunk_size=128, overlap=32)
    chunk_texts = [c["text"] for c in chunks]

    # TODO 1: "model v1": create vectorizer_v1, a TfidfVectorizer that drops English
    #         stop words, keeps at most 500 features and uses single words only
    # TODO 2: build the index with it: fit it on the chunk texts and keep the
    #         vectors it returns as index_vectors
    # TODO 3: "model v2": create vectorizer_v2, which keeps at most 200 features and
    #         uses single words and word pairs, and fit it on the same chunk texts
    raise NotImplementedError("Module 7: implement model_versions - see the lab")

    query = "What is the refund policy for enterprise customers?"

    # Correct: query embedded with v1, searched against the v1 index.
    query_v1 = vectorizer_v1.transform([query])
    from sklearn.metrics.pairwise import cosine_similarity
    sims_correct = cosine_similarity(query_v1, index_vectors)[0]
    top_correct = np.argsort(sims_correct)[::-1][:3]

    print("=== CORRECT: Query model matches index model ===")
    print(f"Query: \"{query}\"")
    for i, idx in enumerate(top_correct):
        print(f"  [{i+1}] score={sims_correct[idx]:.3f} | doc={chunks[idx]['doc_id']} | {chunks[idx]['text'][:60]}...")

    # TODO 1: embed the query with vectorizer_v2 as a dense array, query_v2
    # TODO 2: copy it into query_v2_padded, a row of zeros as wide as the v1 index,
    #         so that the comparison can run at all
    # TODO 3: compute its cosine similarity to index_vectors as sims_wrong, and the
    #         indices of the three highest scores, best first, as top_wrong
    raise NotImplementedError("Module 7: implement drifted_search - see the lab")

    print(f"\n=== DRIFT: v2 query searched against the v1 index ===")
    print(f"Query: \"{query}\"")
    for i, idx in enumerate(top_wrong):
        print(f"  [{i+1}] score={sims_wrong[idx]:.3f} | doc={chunks[idx]['doc_id']} | {chunks[idx]['text'][:60]}...")

    # Compare document ids, not just scores, because ranking changes are what users actually feel.
    correct_docs = [chunks[idx]["doc_id"] for idx in top_correct]
    wrong_docs = [chunks[idx]["doc_id"] for idx in top_wrong]

    print(f"\n=== COMPARISON ===")
    print(f"  Correct top-3 docs: {correct_docs}")
    print(f"  Drifted top-3 docs: {wrong_docs}")
    print(f"  Correct top-1 score: {sims_correct[top_correct[0]]:.3f}")
    print(f"  Drifted top-1 score: {sims_wrong[top_wrong[0]]:.3f}")
    match = correct_docs == wrong_docs
    print(f"  Results match: {match}")
    if not match:
        print("  WARNING: Version drift caused retrieval to return DIFFERENT documents!")
        print("  This failure is silent - no errors, no HTTP failures, just wrong answers.")


if __name__ == "__main__":
    simulate_version_drift()
