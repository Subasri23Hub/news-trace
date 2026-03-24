import json
import numpy as np
from src.core.embeddings import get_embedding
from src.config import DATA_PATH, TOP_K

# Load articles/faqs from disk once
with open(DATA_PATH, "r") as f:
    faqs = json.load(f)


def retrieve(query, vector_store, top_k=TOP_K):
    """
    Retrieve the top_k most semantically similar articles for a query.
    Matches your existing code exactly.

    Args:
        query:        User's search string or original claim
        vector_store: A VectorStore instance with articles already indexed
        top_k:        How many results to return

    Returns:
        List of article dicts from faqs.json
    """
    query_vec = get_embedding(query)
    indices   = vector_store.search(query_vec, k=top_k)
    results   = [faqs[i] for i in indices]
    return results


def retrieve_with_drift(query, vector_store, top_k=TOP_K):
    """
    Extended retrieval that also computes semantic drift scores.

    Returns:
        List of dicts — each article enriched with:
          - similarity_score  (0.0 to 1.0, higher = more similar)
          - drift_percent     (0 to 100, higher = more distorted)
          - drift_label       (human-readable label)
    """
    query_vec          = get_embedding(query)
    indices, scores    = vector_store.search_with_scores(query_vec, k=top_k)

    results = []
    for idx, score in zip(indices, scores):
        if idx < 0 or idx >= len(faqs):
            continue

        article = dict(faqs[idx])   # copy so we don't mutate original

        # Cosine similarity is already in [-1, 1]; clamp to [0, 1]
        similarity   = max(0.0, min(1.0, float(score)))
        drift_pct    = round((1 - similarity) * 100, 1)

        article["similarity_score"] = round(similarity, 4)
        article["drift_percent"]    = drift_pct
        article["drift_label"]      = classify_drift(drift_pct)
        results.append(article)

    return results


def classify_drift(drift_pct: float) -> str:
    """Map a drift percentage to a human-readable label."""
    if drift_pct < 10:
        return "Faithful"
    elif drift_pct < 25:
        return "Slightly altered"
    elif drift_pct < 45:
        return "Noticeably distorted"
    elif drift_pct < 65:
        return "Heavily distorted"
    else:
        return "Unrecognizable"
