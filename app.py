"""
Fake News Lineage Tracker — Streamlit App
Run with: streamlit run app.py
"""

import os
import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from src.core.embeddings import get_embedding, get_embeddings_batch
from src.core.vector_store import VectorStore
from src.core.retrieval import classify_drift
from src.news_fetcher import fetch_articles, get_demo_articles, validate_api_key

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NewsTrace — Fake News Lineage Tracker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"   # hide sidebar completely
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Inter:wght@400;500;600&display=swap');

  .stApp { background-color: #f5f6fa; }
  section[data-testid="stSidebar"] { display: none; }
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 2rem; max-width: 960px; }

  .big-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem; font-weight: 800;
    color: #0f172a; line-height: 1.1; margin-bottom: 6px;
  }
  .big-title span { color: #2563eb; }
  .subtitle-text {
    font-size: 0.9rem; color: #64748b;
    margin-bottom: 24px; font-family: 'Inter', sans-serif;
  }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.72rem; font-weight: 600; font-family: 'Inter', sans-serif; letter-spacing: 0.03em;
  }
  .badge-faithful   { background:#dcfce7; color:#15803d; border:1px solid #86efac; }
  .badge-slight     { background:#d1fae5; color:#065f46; border:1px solid #6ee7b7; }
  .badge-noticeable { background:#fef9c3; color:#854d0e; border:1px solid #fde047; }
  .badge-heavy      { background:#ffedd5; color:#9a3412; border:1px solid #fdba74; }
  .badge-unrec      { background:#fee2e2; color:#991b1b; border:1px solid #fca5a5; }
  .article-card {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb; padding: 18px 22px;
    margin-bottom: 12px; border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  .card-source {
    font-family: 'Inter', sans-serif; font-size: 0.72rem; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px;
  }
  .card-title { font-size: 1rem; font-weight: 600; color: #0f172a; margin-bottom: 6px; line-height: 1.4; font-family: 'Inter', sans-serif; }
  .card-content { font-size: 0.84rem; color: #475569; line-height: 1.6; margin-bottom: 10px; font-family: 'Inter', sans-serif; }
  .card-footer { display: flex; align-items: center; gap: 12px; font-size: 0.75rem; color: #94a3b8; font-family: 'Inter', sans-serif; }
  .metric-box {
    background: #ffffff; border: 1px solid #e2e8f0;
    padding: 20px 16px; text-align: center; border-radius: 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
  }
  .metric-value { font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800; color: #2563eb; }
  .metric-value.danger { color: #dc2626; }
  .metric-label { font-size: 0.7rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.12em; font-family: 'Inter', sans-serif; margin-top: 4px; }
  .drift-bar-wrap { width: 100%; background: #e2e8f0; height: 5px; border-radius: 99px; margin-top: 4px; }
  .drift-bar-fill { height: 5px; border-radius: 99px; }
  .legend-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 8px; font-family: 'Inter', sans-serif; font-size: 0.78rem; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
DRIFT_COLORS = {
    "Faithful":             ("#15803d", "faithful"),
    "Slightly altered":     ("#065f46", "slight"),
    "Noticeably distorted": ("#854d0e", "noticeable"),
    "Heavily distorted":    ("#9a3412", "heavy"),
    "Unrecognizable":       ("#991b1b", "unrec"),
}

def drift_color(label):
    return DRIFT_COLORS.get(label, ("#e8ff47", "slight"))

def format_date(iso):
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%d %b %Y")
    except:
        return iso

def build_vector_store(articles):
    vs = VectorStore()
    texts = [f"{a['title']}. {a['content']}" for a in articles]
    vs.add(get_embeddings_batch(texts))
    return vs

def run_lineage(claim, articles):
    # Step 1: Sort articles chronologically first
    sorted_articles = sorted(articles, key=lambda x: x.get("published_at", ""))

    # Step 2: The FIRST article (earliest) is the "original" source
    # We compare ALL other articles against it — that is true lineage tracking
    # We also compare against the user query to filter only relevant articles
    query_vec    = get_embedding(claim)
    original_vec = get_embedding(
        f"{sorted_articles[0]['title']}. {sorted_articles[0]['content']}"
    )

    results = []
    for i, art in enumerate(sorted_articles):
        art = dict(art)
        art_vec = get_embedding(f"{art['title']}. {art['content']}")

        # Similarity to user query — to check if article is even relevant
        query_sim = max(0.0, min(1.0, float(
            np.dot(query_vec, art_vec) /
            (np.linalg.norm(query_vec) * np.linalg.norm(art_vec) + 1e-9)
        )))

        if i == 0:
            # First article = original, drift is 0
            sim       = 1.0
            drift_pct = 0.0
        else:
            # Compare this article against the FIRST article (original source)
            sim = max(0.0, min(1.0, float(
                np.dot(original_vec, art_vec) /
                (np.linalg.norm(original_vec) * np.linalg.norm(art_vec) + 1e-9)
            )))
            drift_pct = round((1 - sim) * 100, 1)

        art["similarity_score"]   = round(sim, 4)
        art["query_relevance"]    = round(query_sim * 100, 1)
        art["drift_percent"]      = drift_pct
        art["drift_label"]        = classify_drift(drift_pct)
        results.append(art)

    return results

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='big-title'>NewsTrace — Fake News<br><span>Lineage Tracker</span></div>
<div class='subtitle-text'>Track how a story drifts and distorts across sources · Transformers + FAISS · Sourcesys Technologies</div>
""", unsafe_allow_html=True)

# ── API status bar (always visible) ───────────────────────────────────────────
has_key    = bool(os.getenv("NEWSAPI_KEY", "").strip())
key_status = validate_api_key()

if key_status["valid"]:
    st.success(f"NewsAPI connected — live news search enabled")
else:
    st.warning(f"NewsAPI not connected ({key_status['message']}) — demo data will be used. Get a free key at newsapi.org")

# ── Controls row (on main page, always visible) ───────────────────────────────
c1, c2, c3 = st.columns([2, 2, 2])
with c1:
    use_demo = st.toggle("Use demo data", value=not has_key)
with c2:
    days_back = st.slider("Days back", 7, 90, 30, disabled=use_demo)
with c3:
    max_articles = st.slider("Max articles", 5, 20, 10, disabled=use_demo)

# ── Drift legend ──────────────────────────────────────────────────────────────
st.markdown(
    "<div class='legend-row'>" +
    "".join([f"<span style='color:{c};'>▮ {l}</span>" for l, (c, _) in DRIFT_COLORS.items()]) +
    "</div>",
    unsafe_allow_html=True
)

st.divider()

# ── Search bar ─────────────────────────────────────────────────────────────────
col_input, col_btn, col_demo = st.columns([5, 1, 2])
with col_input:
    claim = st.text_input(
        label="claim",
        placeholder="Enter a news claim or headline to track...",
        label_visibility="collapsed"
    )
with col_btn:
    track_btn = st.button("Track →", use_container_width=True, type="primary")
with col_demo:
    demo_btn = st.button("▶ Run demo", use_container_width=True)

# ── Run ────────────────────────────────────────────────────────────────────────
run_claim = None
run_demo  = False

if demo_btn:
    run_demo  = True
    run_claim = "Study: AI automation may affect 15% of tasks in some occupations"
elif track_btn and claim.strip():
    run_claim = claim.strip().strip('"').strip("'").strip()

if run_claim:
    with st.spinner("Fetching articles..."):
        if use_demo or run_demo:
            articles  = get_demo_articles()
            fetch_src = "demo"
            fetch_msg = "demo data loaded"
        else:
            result    = fetch_articles(run_claim, days_back=days_back, max_articles=max_articles)
            articles  = result["articles"]
            fetch_src = result["source"]
            fetch_msg = result["message"]

    if fetch_src == "newsapi":
        st.success(f"NewsAPI — {fetch_msg}")
    else:
        st.info(f"Demo mode — {fetch_msg}")

    if not articles:
        st.error("No articles found. Try demo mode or different keywords.")
        st.stop()

    with st.spinner("Embedding articles and computing drift scores..."):
        results = run_lineage(run_claim, articles)

    if not results:
        st.error("Could not compute lineage. Try again.")
        st.stop()

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.divider()
    avg_drift = np.mean([r["drift_percent"] for r in results])
    max_drift = max(r["drift_percent"] for r in results)
    worst     = max(results, key=lambda x: x["drift_percent"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"<div class='metric-box'><div class='metric-value'>{len(results)}</div><div class='metric-label'>Sources tracked</div></div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-box'><div class='metric-value'>{avg_drift:.1f}%</div><div class='metric-label'>Avg drift</div></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-box'><div class='metric-value danger'>{max_drift:.1f}%</div><div class='metric-label'>Max drift</div></div>", unsafe_allow_html=True)
    with m4:
        st.markdown(f"<div class='metric-box'><div class='metric-value danger' style='font-size:1rem;padding-top:10px;color:#dc2626;'>{worst['source']}</div><div class='metric-label'>Most distorted</div></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background:#eff6ff;border:1px solid #bfdbfe;border-left:4px solid #2563eb;
                padding:14px 20px;margin:20px 0 8px;font-family:monospace;font-size:0.85rem;color:#9090a8;'>
      <span style='color:#e8ff47;'>Original claim:</span> "{run_claim}"
    </div>""", unsafe_allow_html=True)

    # ── Timeline ──────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("<span style='font-size:0.7rem;letter-spacing:0.15em;text-transform:uppercase;color:#94a3b8;font-family:Inter,sans-serif;'>Story lineage — chronological order</span>", unsafe_allow_html=True)

    for article in results:
        color, badge_cls = drift_color(article["drift_label"])
        is_worst  = (article["source"] == worst["source"] and article["drift_percent"] == worst["drift_percent"])
        worst_tag = " 🏴 Most distorted" if is_worst else ""
        bar_width = min(article["drift_percent"], 100)
        border    = color if article["drift_percent"] > 40 else "#1e1e2e"

        st.markdown(f"""
        <div class='article-card' style='border-left-color:{border};'>
          <div class='card-source'>{format_date(article.get('published_at',''))} &nbsp;·&nbsp; {article['source']}{worst_tag}</div>
          <div class='card-title'>{article['title']}</div>
          <div class='card-content'>{article.get('content','')[:280]}...</div>
          <div class='card-footer'>
            <span class='badge badge-{badge_cls}'>{article['drift_label']}</span>
            <div style='flex:1;max-width:200px;'>
              <div class='drift-bar-wrap'><div class='drift-bar-fill' style='width:{bar_width}%;background:{color};'></div></div>
            </div>
            <span style='color:{color};font-weight:600;'>{article['drift_percent']}% drift</span>
            <span style='color:#94a3b8;'>vs original: {article['similarity_score']}</span>
            <span style='color:#94a3b8;'>relevance: {article['query_relevance']}%</span>
          </div>
        </div>""", unsafe_allow_html=True)

        with st.expander(f"🔍 Analyse — {article['source']}"):
            st.markdown(f"**Full content:** {article.get('content', 'N/A')}")
            st.markdown(f"**Similarity to original article:** `{article['similarity_score']}`")
            st.markdown(f"**Query relevance:** `{article['query_relevance']}%`")
            st.markdown(f"**Drift from original:** `{article['drift_percent']}%` — _{article['drift_label']}_")
            st.progress(int(min(article['drift_percent'], 100)))
            if article.get("url"):
                st.markdown(f"[Read original article →]({article['url']})")

    # ── Chart ─────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("<span style='font-size:0.7rem;letter-spacing:0.15em;text-transform:uppercase;color:#94a3b8;font-family:Inter,sans-serif;'>Drift over time</span>", unsafe_allow_html=True)
    df = pd.DataFrame({"Source": [r["source"] for r in results], "Drift %": [r["drift_percent"] for r in results]})
    st.bar_chart(df.set_index("Source"), color="#2563eb", height=240)

else:
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;border:2px dashed #e2e8f0;margin-top:20px;background:#fff;border-radius:12px;'>
      <div style='font-size:2.5rem;margin-bottom:16px;'>📡</div>
      <div style='font-family:Inter,sans-serif;color:#94a3b8;font-size:0.9rem;'>
        Enter a news claim above and click <strong style='color:#2563eb;'>Track →</strong> or click <strong style='color:#2563eb;'>▶ Run demo</strong>
      </div>
    </div>""", unsafe_allow_html=True)
