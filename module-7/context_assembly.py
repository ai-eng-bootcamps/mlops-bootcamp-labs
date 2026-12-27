"""Context assembly and token cost estimation for RAG pipeline."""

import re

try:
    import tiktoken
except ImportError:
    tiktoken = None

from retrieval import SimpleRetriever


SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. Answer questions based only on "
    "the provided context. If the context does not contain the answer, say "
    "'I don't have enough information to answer that question.' "
    "Do not invent information."
)

# Pricing snapshot: early 2026, gpt-6-luna December 2026 (illustrative - verify on provider pricing pages)
MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},        # per 1M tokens
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}


def _simple_encode(text: str) -> list[str]:
    """Fallback tokenizer for offline lab runs."""
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def _get_tokenizer(model: str):
    """Use tiktoken when available; otherwise use a local approximation."""
    if tiktoken is not None:
        try:
            enc = tiktoken.encoding_for_model(model)
            return enc.encode
        except Exception:
            # Use the local fallback if tiktoken is unavailable or cannot initialize for this model.
            pass
    return _simple_encode


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in text."""
    encode = _get_tokenizer(model)
    return len(encode(text))


def assemble_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    """Assemble the full prompt from system prompt, chunks, and query."""
    # TODO 1: turn each retrieved chunk into a labelled part: a "[Document N - <title>]:"
    #         line (N counts from 1) followed by the chunk's text
    # TODO 2: join the parts with a blank line between them
    # TODO 3: return one string: "System: " and SYSTEM_PROMPT, then "Context:" and the
    #         joined parts, then "Question: " and the query, then "Answer:", with a
    #         blank line between the sections
    raise NotImplementedError("Module 7: implement assemble_prompt - see the lab")


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "gpt-6-luna",
) -> float:
    """Estimate cost for a single request."""
    # TODO 1: look up the model's input and output prices in MODEL_PRICING
    # TODO 2: prices are per 1M tokens: multiply each token count by its price and
    #         divide by 1,000,000
    # TODO 3: return the input cost plus the output cost
    raise NotImplementedError("Module 7: implement estimate_cost - see the lab")


def analyze_request(query: str, k: int = 3, chunk_size: int = 128, max_tokens: int = 200):
    """Full analysis of a single RAG request: assembly, tokens, cost."""
    retriever = SimpleRetriever(chunk_size=chunk_size, overlap=chunk_size // 4)
    results = retriever.retrieve(query, k=k)

    # Count tokens on the fully assembled prompt, not just the raw user query.
    prompt = assemble_prompt(query, results)
    input_tokens = count_tokens(prompt)

    print(f"\n{'=' * 60}")
    print(f"Query: \"{query}\"")
    print(f"Parameters: k={k}, chunk_size={chunk_size}, max_tokens={max_tokens}")
    print(f"{'=' * 60}")
    print(f"  System prompt tokens: {count_tokens(SYSTEM_PROMPT)}")
    print(f"  Retrieved context tokens: {sum(r['token_count'] for r in results)}")
    print(f"  Query tokens: {count_tokens(query)}")
    print(f"  Total assembled prompt tokens: {input_tokens}")
    print(f"  Max output tokens: {max_tokens}")
    print(f"  Total token budget (input + max output): {input_tokens + max_tokens}")
    print()

    # Cost per request across models
    print("  Cost per request (assuming max output):")
    for model_name in MODEL_PRICING:
        cost = estimate_cost(input_tokens, max_tokens, model=model_name)
        print(f"    {model_name:20s}: ${cost:.6f}")

    # Cost at scale
    print()
    print("  Cost at scale (10,000 requests/day, assuming max output):")
    for model_name in MODEL_PRICING:
        cost = estimate_cost(input_tokens, max_tokens, model=model_name)
        # This is a simple linear scaling estimate: per-request cost times request volume.
        daily = cost * 10_000
        monthly = daily * 30
        print(f"    {model_name:20s}: ${daily:.2f}/day = ${monthly:.2f}/month")

    return input_tokens


def compare_parameters():
    """Show how parameter choices affect cost."""
    query = "What is the refund policy for enterprise customers?"

    print("\n\n" + "#" * 60)
    print("PARAMETER COMPARISON: How choices affect token count and cost")
    print("#" * 60)

    print("\n--- Varying k (number of retrieved chunks) ---")
    print(f"{'k':>4} | {'Input Tokens':>13} | {'gpt-6-luna cost':>17} | {'GPT-4o cost':>12}")
    print("-" * 55)
    for k in [1, 3, 5, 10]:
        retriever = SimpleRetriever(chunk_size=128, overlap=32)
        results = retriever.retrieve(query, k=k)
        prompt = assemble_prompt(query, results)
        input_tokens = count_tokens(prompt)
        cost_luna = estimate_cost(input_tokens, 200, model="gpt-6-luna")
        cost_4o = estimate_cost(input_tokens, 200, model="gpt-4o")
        print(f"{k:>4} | {input_tokens:>13} | ${cost_luna:>15.6f} | ${cost_4o:>10.6f}")

    print("\n--- Varying chunk_size ---")
    print(f"{'size':>6} | {'Input Tokens':>13} | {'gpt-6-luna cost':>17} | {'GPT-4o cost':>12}")
    print("-" * 57)
    for chunk_size in [64, 128, 256, 512]:
        retriever = SimpleRetriever(chunk_size=chunk_size, overlap=chunk_size // 4)
        results = retriever.retrieve(query, k=3)
        prompt = assemble_prompt(query, results)
        input_tokens = count_tokens(prompt)
        cost_luna = estimate_cost(input_tokens, 200, model="gpt-6-luna")
        cost_4o = estimate_cost(input_tokens, 200, model="gpt-4o")
        print(f"{chunk_size:>6} | {input_tokens:>13} | ${cost_luna:>15.6f} | ${cost_4o:>10.6f}")

    print("\n--- Varying max_tokens (output budget) ---")
    print(f"{'max_tokens':>11} | {'gpt-6-luna cost':>17} | {'GPT-4o cost':>12} | {'Note':>20}")
    print("-" * 70)
    retriever = SimpleRetriever(chunk_size=128, overlap=32)
    results = retriever.retrieve(query, k=3)
    prompt = assemble_prompt(query, results)
    input_tokens = count_tokens(prompt)
    for max_tokens in [50, 200, 500, 1000, 4096]:
        cost_luna = estimate_cost(input_tokens, max_tokens, model="gpt-6-luna")
        cost_4o = estimate_cost(input_tokens, max_tokens, model="gpt-4o")
        note = ""
        if max_tokens == 50:
            note = "single sentence"
        elif max_tokens == 200:
            note = "short paragraph"
        elif max_tokens == 4096:
            note = "UNBOUNDED - risk!"
        print(f"{max_tokens:>11} | ${cost_luna:>15.6f} | ${cost_4o:>10.6f} | {note:>20}")


if __name__ == "__main__":
    analyze_request(
        "What is the refund policy for enterprise customers?",
        k=3,
        chunk_size=128,
        max_tokens=200,
    )
    compare_parameters()
