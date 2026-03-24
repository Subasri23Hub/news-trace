# NewsTrace — Fake News Lineage Tracker

> Track how a news story **drifts and distorts** as it spreads across sources — powered by Sentence Transformers and FAISS vector search.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## What is NewsTrace?

When a news story breaks, different outlets report it differently — some accurately, some exaggerated, some completely distorted. NewsTrace automatically detects and visualizes this **semantic drift**.

You enter a claim or headline → NewsTrace fetches related articles → embeds them using a transformer model → stores them in a FAISS vector index → computes how far each article has drifted from the original → displays a chronological lineage timeline.

---

## How it works

```
User enters claim
       ↓
NewsAPI fetches related articles
       ↓
Sentence Transformer embeds each article → dense vectors
       ↓
FAISS stores all vectors
       ↓
Cosine similarity computed against original article
       ↓
Drift score = (1 - similarity) × 100%
       ↓
Streamlit displays chronological lineage timeline
```

### Drift scale

| Drift % | Label | Meaning |
|---------|-------|---------|
| 0 – 10% | ✅ Faithful | Very close to original |
| 10 – 25% | 🟡 Slightly altered | Minor rewording |
| 25 – 45% | 🟠 Noticeably distorted | Key facts changed |
| 45 – 65% | 🔴 Heavily distorted | Major exaggeration |
| 65 – 100% | ⛔ Unrecognizable | Completely different story |

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Transformer model | `sentence-transformers` — all-MiniLM-L6-v2 |
| Vector database | FAISS (IndexFlatIP — cosine similarity) |
| News data | NewsAPI.org (free tier) |
| Frontend | Streamlit |
| Language | Python 3.10+ |

---

## Project structure

```
NewsTrace/
├── app.py                  ← Streamlit frontend (run this)
├── requirements.txt        ← Python dependencies
├── .env.example            ← API key template
├── .gitignore
│
├── src/                    ← Core package
│   ├── config.py           ← Paths and settings
│   ├── news_fetcher.py     ← NewsAPI integration + demo data
│   ├── prompts.py          ← LLM prompt templates
│   └── core/
│       ├── embeddings.py   ← Transformer model wrapper
│       ├── vector_store.py ← FAISS vector index class
│       └── retrieval.py    ← Semantic search + drift scoring
│
├── data/
│   └── faqs.json           ← Sample articles for demo mode
│
└── .streamlit/
    └── config.toml         ← Light theme config
```

---

## Getting started

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/NewsTrace.git
cd NewsTrace
```

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your NewsAPI key

Get a free key at [newsapi.org/register](https://newsapi.org/register) — takes 1 minute.

```bash
# Copy the template
cp .env.example .env
```

Open `.env` and add your key:
```
NEWSAPI_KEY=your_api_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

> **No API key?** Click **▶ Run demo** — works fully offline with pre-built articles.

---

## Usage

1. Type a news claim or headline in the search box
2. Click **Track →**
3. The app fetches related articles from NewsAPI
4. Each article is embedded and compared against the earliest article (original source)
5. A chronological timeline shows drift scores per source
6. Expand any article card for detailed analysis

---

## Debug

If NewsAPI isn't connecting, run the debug script:

```bash
python debug_newsapi.py
```

This tests your API key and prints exactly what's going wrong.

---

## Acknowledgements

- [Sentence Transformers](https://www.sbert.net/) — semantic embeddings
- [FAISS](https://github.com/facebookresearch/faiss) — vector similarity search by Meta
- [NewsAPI](https://newsapi.org/) — live news data
- [Streamlit](https://streamlit.io/) — frontend framework

---

Built as part of the **Gen AI Internship** at **Sourcesys Technologies**, 2025.
