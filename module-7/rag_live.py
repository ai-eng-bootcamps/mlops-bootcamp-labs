"""End-to-end RAG with a live LLM call via any OpenAI-compatible endpoint."""

import os
import tomllib
from pathlib import Path

from openai import OpenAI

from retrieval import SimpleRetriever
from context_assembly import MODEL_PRICING, SYSTEM_PROMPT, assemble_prompt, count_tokens, estimate_cost


def load_llm_config() -> dict:
    """The [llm] settings in the llm.toml next to this file."""
    with open(Path(__file__).with_name("llm.toml"), "rb") as fh:
        return tomllib.load(fh)["llm"]


def get_api_key(env: str) -> str:
    """The API key from the environment variable that api_key_env names ("" means no key)."""
    if not env:
        return "none"  # the OpenAI client needs some string; Ollama ignores it
    key = os.environ.get(env, "").strip()
    if not key:
        raise SystemExit(f"{env} is not set: set it to your API key as Part 4 of the lab shows, "
                         "then close your terminal and open a new one")
    return key


def rag_query(query: str, k: int = 3, chunk_size: int = 128, max_tokens: int = 200):
    """Execute a full RAG pipeline with a live LLM call."""
    config = load_llm_config()
    base_url = config["base_url"]
    model = config["model"]

    # The same client works with OpenAI and with OpenAI-compatible endpoints like Ollama and Gemini.
    client = OpenAI(api_key=get_api_key(config["api_key_env"]), base_url=base_url)

    # Retrieve
    retriever = SimpleRetriever(chunk_size=chunk_size, overlap=chunk_size // 4)
    results = retriever.retrieve(query, k=k)

    print(f"\nQuery: \"{query}\"")
    print(f"Retrieved {len(results)} chunks:")
    for i, r in enumerate(results):
        print(f"  [{i+1}] score={r['similarity_score']:.3f} from '{r['doc_id']}'")

    # Assemble
    # This is all the text the model will get: system instructions, context, and question.
    prompt = assemble_prompt(query, results)
    input_tokens = count_tokens(prompt)
    print(f"\nAssembled prompt: {input_tokens} input tokens")

    # TODO 1: build messages: a system message holding SYSTEM_PROMPT, and a user message
    #         holding the assembled prompt without its "System: ..." part, so that the
    #         model gets the instructions once
    # TODO 2: call client.chat.completions.create() with the model and the messages
    #         and keep the result as response. Cap the output at max_tokens: OpenAI's
    #         gpt-6 models take the cap as max_completion_tokens, with
    #         reasoning_effort="none" and no temperature; every other endpoint takes
    #         max_tokens and temperature=0.0
    raise NotImplementedError("Module 7: implement generate - see the lab")

    answer = response.choices[0].message.content
    usage = response.usage
    # Some OpenAI-compatible endpoints omit usage, so keep a fallback path.
    output_tokens = usage.completion_tokens if usage else None
    actual_input = usage.prompt_tokens if usage else input_tokens

    output_label = output_tokens if output_tokens is not None else "unknown"
    print(f"\nResponse ({output_label} output tokens):")
    print(f"  {answer}")

    # Cost
    cost_model = config["cost_model"]
    # Local model names usually are not in MODEL_PRICING, so cost reporting is optional.
    if cost_model in MODEL_PRICING and output_tokens is not None:
        cost = estimate_cost(actual_input, output_tokens, model=cost_model)
        print(f"\nActual cost: ${cost:.6f} (using {cost_model} pricing)")
    else:
        print("\nActual cost: skipped (no cost_model set in llm.toml, or the endpoint does not expose token usage)")

    print(f"  Input tokens (actual): {actual_input}")
    print(f"  Output tokens (actual): {output_label}")


if __name__ == "__main__":
    queries = [
        "What is the refund policy for enterprise customers?",
        "How many API requests per minute on the enterprise tier?",
        "How do I configure Kubernetes autoscaling?",  # no match in corpus
    ]
    for query in queries:
        rag_query(query)
        print("\n" + "-" * 60)
