"""Analyze how chunk size affects the corpus."""

from corpus import DOCUMENTS
from chunker import chunk_corpus, count_tokens


def analyze(chunk_size: int, overlap: int):
    """Print chunk analysis for given parameters."""
    chunks = chunk_corpus(DOCUMENTS, chunk_size=chunk_size, overlap=overlap)
    total_tokens = sum(c["token_count"] for c in chunks)

    print(f"\n--- Chunk size: {chunk_size} tokens, Overlap: {overlap} tokens ---")
    print(f"  Documents: {len(DOCUMENTS)}")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Total tokens across all chunks: {total_tokens}")
    print(f"  Avg tokens per chunk: {total_tokens / len(chunks):.0f}")

    # Show chunks from one document to see the splits
    refund_chunks = [c for c in chunks if c["doc_id"] == "refund-policy"]
    print(f"  Chunks from 'refund-policy': {len(refund_chunks)}")
    for c in refund_chunks:
        preview = c["text"][:80].replace("\n", " ")
        print(f"    [{c['chunk_index']}] ({c['token_count']} tokens) {preview}...")


if __name__ == "__main__":
    # Show the raw document sizes first
    print("=== Document sizes ===")
    for doc in DOCUMENTS:
        tokens = count_tokens(doc["content"])
        print(f"  {doc['id']}: {tokens} tokens")

    # Compare chunk sizes
    analyze(chunk_size=64, overlap=16)
    analyze(chunk_size=128, overlap=32)
    analyze(chunk_size=256, overlap=64)
    analyze(chunk_size=512, overlap=128)
