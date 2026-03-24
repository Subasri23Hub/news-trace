from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

# Load once at module level — avoids reloading on every call
_model = None

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_embedding(text: str) -> list:
    """
    Convert a piece of text into a dense embedding vector.

    Args:
        text: Any string — headline, article body, or user query

    Returns:
        List of floats (length 384 for all-MiniLM-L6-v2)
    """
    model = _get_model()
    return model.encode(text).tolist()


def get_embeddings_batch(texts: list) -> list:
    """
    Embed a list of texts in one efficient batch call.

    Args:
        texts: List of strings

    Returns:
        List of embedding vectors
    """
    model = _get_model()
    return model.encode(texts, batch_size=32, show_progress_bar=False).tolist()
