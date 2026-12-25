"""Fixed-size text chunker with configurable overlap."""

import re

try:
    import tiktoken
except ImportError:
    tiktoken = None


def _simple_encode(text: str) -> list[str]:
    """Fallback tokenizer for offline lab runs."""
    # Split into word-like tokens and punctuation so counts roughly track an LLM tokenizer.
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def _simple_decode(tokens: list[str]) -> str:
    """Best-effort reconstruction for chunk previews."""
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([({\[] )", lambda m: m.group(0).replace(" ", ""), text)
    text = re.sub(r" ([)}\]])", r"\1", text)
    return text


def _get_tokenizer(model: str):
    """Use tiktoken when available; otherwise use a local approximation."""
    if tiktoken is not None:
        try:
            enc = tiktoken.encoding_for_model(model)
            return enc.encode, enc.decode
        except Exception:
            # Fall back silently so the lab still works offline or without downloaded tokenizer data.
            pass
    return _simple_encode, _simple_decode


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in text using the specified model's tokenizer."""
    encode, _ = _get_tokenizer(model)
    return len(encode(text))


def chunk_text(text: str, chunk_size: int = 128, overlap: int = 32, model: str = "gpt-4o") -> list[dict]:
    """
    Split text into chunks of approximately chunk_size tokens with overlap.

    Returns a list of dicts with keys: text, token_count, chunk_index.
    """
    # TODO 1: get encode and decode from _get_tokenizer(model) and encode the text into tokens
    # TODO 2: walk the tokens in windows of chunk_size tokens; decode each window and
    #         append a dict with its text, token_count and chunk_index
    # TODO 3: stop after the window that reaches the end of the tokens
    # TODO 4: otherwise move the start forward by chunk_size - overlap, so that
    #         adjacent chunks share overlap tokens, and count up the chunk index
    # TODO 5: return the list of chunks
    raise NotImplementedError("Module 7: implement chunk_text - see the lab")


def chunk_corpus(documents: list[dict], chunk_size: int = 128, overlap: int = 32) -> list[dict]:
    """
    Chunk all documents in the corpus.

    Returns chunks with document metadata attached.
    """
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc["content"], chunk_size=chunk_size, overlap=overlap)
        for chunk in chunks:
            # Keep provenance so retrieved chunks can be traced back to their source document.
            chunk["doc_id"] = doc["id"]
            chunk["doc_title"] = doc["title"]
            all_chunks.append(chunk)
    return all_chunks
