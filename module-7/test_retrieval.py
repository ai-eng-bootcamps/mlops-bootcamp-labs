"""Test retrieval quality with different queries and parameters."""

from retrieval import SimpleRetriever, print_results


def run_retrieval_tests():
    """Run a set of test queries and observe retrieval behavior."""

    print("=" * 70)
    print("RETRIEVAL TEST: chunk_size=128, k=3")
    print("=" * 70)

    retriever = SimpleRetriever(chunk_size=128, overlap=32)

    # Test queries - some should match well, some poorly
    queries = [
        "What is the refund policy for enterprise customers?",
        "How many API requests can I make per minute?",
        "What happens during a SEV-1 incident?",
        "How do I deploy to production?",
        "What is the OAuth token expiration time?",
        # This query is intentionally vague - observe retrieval quality
        "Tell me about limits and timeouts",
        # This query has no good match in the corpus
        "How do I configure Kubernetes pod autoscaling?",
    ]

    for query in queries:
        results = retriever.retrieve(query, k=3)
        print_results(query, results)

    # Now compare with different k values
    print("\n" + "=" * 70)
    print("EFFECT OF k ON RETRIEVAL")
    print("=" * 70)

    query = "What is the refund policy for enterprise customers?"
    for k in [1, 3, 5, 10]:
        results = retriever.retrieve(query, k=k)
        scores = [r["similarity_score"] for r in results]
        relevant = [r for r in results if r["doc_id"] == "refund-policy"]
        print(f"  k={k:2d} | scores: {[f'{s:.3f}' for s in scores]} | relevant chunks: {len(relevant)}/{k}")

    # Compare chunk sizes
    print("\n" + "=" * 70)
    print("EFFECT OF CHUNK SIZE ON RETRIEVAL")
    print("=" * 70)

    query = "What is the refund policy for enterprise customers?"
    for chunk_size in [64, 128, 256, 512]:
        retriever_variant = SimpleRetriever(chunk_size=chunk_size, overlap=chunk_size // 4)
        results = retriever_variant.retrieve(query, k=3)
        relevant = [r for r in results if r["doc_id"] == "refund-policy"]
        top_score = results[0]["similarity_score"] if results else 0
        print(f"  chunk_size={chunk_size:3d} | top score={top_score:.3f} | relevant in top-3: {len(relevant)}/3")


if __name__ == "__main__":
    run_retrieval_tests()
