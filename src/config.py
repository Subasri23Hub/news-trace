import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "faqs.json")
INDEX_PATH = os.path.join(BASE_DIR, "data", "faiss.index")

# ── Embedding model ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast, lightweight, great for semantic search
EMBEDDING_DIM   = 384                   # dimension for all-MiniLM-L6-v2

# ── Retrieval settings ─────────────────────────────────────────────────────────
TOP_K = 5   # how many similar articles to retrieve per query

# ── NewsAPI (optional — leave blank to use demo data) ─────────────────────────
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

# ── Drift thresholds ───────────────────────────────────────────────────────────
DRIFT_THRESHOLDS = {
    "Faithful":              (0,  10),
    "Slightly altered":      (10, 25),
    "Noticeably distorted":  (25, 45),
    "Heavily distorted":     (45, 65),
    "Unrecognizable":        (65, 100),
}
