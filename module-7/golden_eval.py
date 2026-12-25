"""Offline golden-set regression check for the RAG lab (no API key required).

Compares a candidate answer set against a golden set using deterministic
scoring: normalized exact match plus TF-IDF cosine similarity (the same
vectorizer family the lab's retriever uses).
"""

import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# The golden set: curated queries with reference answers, version-controlled
# alongside the code. In production this is built by hand from real traffic.
GOLDEN_SET = [
    {
        "query": "What is the refund window for standard customers?",
        "reference": "All customers are eligible for a full refund within 30 days of purchase.",
    },
    {
        "query": "How many requests per minute does the standard API tier allow?",
        "reference": "The standard API tier allows 100 requests per minute and 10,000 requests per day.",
    },
    {
        "query": "How long do access tokens last?",
        "reference": "Access tokens expire after 1 hour.",
    },
    {
        "query": "What happens when the rate limit is exceeded?",
        "reference": "The API returns HTTP 429 with a Retry-After header indicating when the client may retry.",
    },
]

# Candidate answers from the system under test. Hardcoded here so the check
# runs offline; in a real pipeline they come from running the candidate system
# (a new prompt version, model, or chunking config) over the golden queries.
CANDIDATE_ANSWERS = [
    # Exact match
    "All customers are eligible for a full refund within 30 days of purchase.",
    # Paraphrase - no exact match, high similarity
    "The standard tier allows 100 API requests per minute and 10,000 per day.",
    # Paraphrase
    "Access tokens are valid for 1 hour before they expire.",
    # Regression - answers a different question entirely
    "Webhook endpoints are exempt from rate limits.",
]

SIMILARITY_THRESHOLD = 0.5


def normalize(text: str) -> str:
    """Lowercase and strip punctuation for exact-match comparison."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def score_pair(reference: str, candidate: str) -> tuple[bool, float]:
    """Return (exact_match, tfidf_cosine_similarity) for one answer pair."""
    # TODO 1: exact match: compare the two answers after normalize()
    # TODO 2: fit a TfidfVectorizer (English stop words) on the two answers and
    #         compute the cosine similarity of their two vectors, as a float
    # TODO 3: return the pair (exact, similarity)
    raise NotImplementedError("Module 7: implement score_pair - see the lab")


def run_regression() -> int:
    # TODO 1: print the header line with the number of cases and the threshold, then a rule
    # TODO 2: score each golden case against its candidate answer with score_pair(); a
    #         case passes on an exact match or a similarity at or above SIMILARITY_THRESHOLD
    # TODO 3: print one [PASS] or [FAIL] line per case; for a failure also print the
    #         reference and the candidate, and count it
    # TODO 4: print a rule and the "N/M passed" line
    # TODO 5: return 1 if any case failed, otherwise 0: this is the exit code
    raise NotImplementedError("Module 7: implement run_regression - see the lab")


if __name__ == "__main__":
    sys.exit(run_regression())
