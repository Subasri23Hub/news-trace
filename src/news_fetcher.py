"""
News Fetcher
============
Priority order:
  1. NewsAPI  — real live articles (needs free API key from newsapi.org)
  2. Demo data — hardcoded articles, always works offline

Get your free key at: https://newsapi.org/register
Then set it in your terminal:
    Windows:   set NEWSAPI_KEY=your_key_here
    Mac/Linux: export NEWSAPI_KEY=your_key_here
Or create a .env file in the project root:
    NEWSAPI_KEY=your_key_here
"""

import os
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

NEWSAPI_KEY  = os.getenv("NEWSAPI_KEY", "")
NEWSAPI_URL  = "https://newsapi.org/v2/everything"
NEWSAPI_TOPS = "https://newsapi.org/v2/top-headlines"


# ── Main entry point ───────────────────────────────────────────────────────────

def fetch_articles(query: str, days_back: int = 30, max_articles: int = 15) -> dict:
    """
    Fetch news articles for a query.

    Returns:
        {
            "articles":  [ {title, content, source, published_at, url}, ... ],
            "source":    "newsapi" | "demo",
            "message":   Human-readable status string
        }
    """
    if not NEWSAPI_KEY:
        return {
            "articles": get_demo_articles(),
            "source":   "demo",
            "message":  "No API key found — showing demo data. Get a free key at newsapi.org"
        }

    result = _fetch_from_newsapi(query, days_back, max_articles)

    if result["success"]:
        return {
            "articles": result["articles"],
            "source":   "newsapi",
            "message":  f"Fetched {len(result['articles'])} real articles from NewsAPI"
        }

    # NewsAPI failed — fall back gracefully to demo
    return {
        "articles": get_demo_articles(),
        "source":   "demo",
        "message":  f"NewsAPI error: {result['error']} — showing demo data instead"
    }


# ── NewsAPI fetcher ────────────────────────────────────────────────────────────

def _fetch_from_newsapi(query: str, days_back: int, max_articles: int) -> dict:
    """
    Internal — calls NewsAPI everything endpoint and returns cleaned articles.
    """
    # Free tier only supports last 30 days — cap it to 29 to be safe
    days_back = min(days_back, 29)
    from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    # Clean query — strip quotes and extra spaces that break the API request
    query = query.strip().strip('"').strip("'").strip()

    params = {
        "q":        query,
        "sortBy":   "publishedAt",
        "language": "en",
        "pageSize": max_articles,
        "apiKey":   NEWSAPI_KEY
    }

    try:
        response = requests.get(NEWSAPI_URL, params=params, timeout=10)

        # Handle known NewsAPI HTTP error codes clearly
        if response.status_code == 401:
            return {"success": False, "error": "Invalid API key — check your NEWSAPI_KEY"}
        if response.status_code == 429:
            return {"success": False, "error": "Rate limit reached — 100 requests/day on free tier"}
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            return {"success": False, "error": data.get("message", "Unknown NewsAPI error")}

        articles = []
        for item in data.get("articles", []):

            # Skip deleted/removed articles
            if not item.get("title") or item["title"] == "[Removed]":
                continue
            if not item.get("source", {}).get("name"):
                continue

            # Free tier gives description (2-3 lines) — good enough for embeddings
            content = (
                item.get("description") or
                item.get("content") or
                item.get("title")
            )

            # Strip the "[+N chars]" suffix NewsAPI adds to truncated content
            if content and "[+" in content:
                content = content.split("[+")[0].strip()

            articles.append({
                "title":        item["title"].strip(),
                "content":      content.strip() if content else "",
                "source":       item["source"]["name"],
                "published_at": item.get("publishedAt", ""),
                "url":          item.get("url", ""),
                "image":        item.get("urlToImage", "")
            })

        if not articles:
            return {"success": False, "error": "No articles found for this query — try different keywords"}

        return {"success": True, "articles": articles}

    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "No internet connection"}
    except requests.exceptions.Timeout:
        return {"success": False, "error": "Request timed out after 10 seconds"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── API key validator ──────────────────────────────────────────────────────────

def validate_api_key() -> dict:
    """
    Ping NewsAPI with a minimal request to check if the key works.
    Call this on app startup to show key status in the sidebar.

    Returns:
        {"valid": True/False, "message": "..."}
    """
    if not NEWSAPI_KEY:
        return {"valid": False, "message": "No API key set"}

    try:
        response = requests.get(
            NEWSAPI_TOPS,
            params={"country": "us", "pageSize": 1, "apiKey": NEWSAPI_KEY},
            timeout=5
        )
        if response.status_code == 200:
            return {"valid": True, "message": "NewsAPI connected"}
        elif response.status_code == 401:
            return {"valid": False, "message": "Invalid API key"}
        else:
            return {"valid": False, "message": f"HTTP {response.status_code}"}
    except Exception as e:
        return {"valid": False, "message": f"Connection error: {e}"}


# ── Demo data ──────────────────────────────────────────────────────────────────

def get_demo_articles() -> list:
    """
    7 handcrafted articles showing the full drift spectrum from
    Faithful → Slightly altered → Noticeably distorted → Unrecognizable.
    Works 100% offline — perfect for presentations.
    """
    return [
        {
            "title":        "Study: AI automation may affect 15% of tasks in some occupations",
            "content":      "A McKinsey report suggests AI could automate roughly 15% of tasks in knowledge work roles, requiring reskilling over several decades. Researchers emphasize this is a gradual transition, not a sudden disruption.",
            "source":       "Reuters",
            "published_at": "2024-03-01T08:00:00Z",
            "url":          ""
        },
        {
            "title":        "AI could change the nature of up to 30% of jobs, economists say",
            "content":      "Goldman Sachs economists estimate generative AI could affect a significant portion of job tasks, though most workers will adapt their roles rather than face outright replacement.",
            "source":       "BBC News",
            "published_at": "2024-03-02T10:30:00Z",
            "url":          ""
        },
        {
            "title":        "Nearly half of all jobs at risk from AI, new report warns",
            "content":      "Artificial intelligence threatens nearly half of all employment, according to alarming new research. Industries from banking to manufacturing face massive upheaval.",
            "source":       "The Daily Express",
            "published_at": "2024-03-03T14:00:00Z",
            "url":          ""
        },
        {
            "title":        "AI APOCALYPSE: Robots set to STEAL every job by 2030",
            "content":      "Shocking new study reveals AI will completely replace human workers within six years. Experts urge governments to act now before mass unemployment devastates every sector.",
            "source":       "TechClickbait.net",
            "published_at": "2024-03-04T09:00:00Z",
            "url":          ""
        },
        {
            "title":        "How AI is actually creating more jobs than it destroys",
            "content":      "While AI automates certain tasks, the World Economic Forum notes technology historically creates more roles than it eliminates. New positions in AI oversight are emerging rapidly.",
            "source":       "The Economist",
            "published_at": "2024-03-05T11:00:00Z",
            "url":          ""
        },
        {
            "title":        "Governments push for AI transition support amid job change concerns",
            "content":      "Several countries announced reskilling programs in response to reports about AI's workforce impact. Focus is on managed transition rather than crisis response.",
            "source":       "Financial Times",
            "published_at": "2024-03-06T07:00:00Z",
            "url":          ""
        },
        {
            "title":        "Workers share real stories of AI displacement — 'It happened overnight'",
            "content":      "Real stories are emerging of workers displaced by automation tools. While economists debate the scale, for individuals the impact is immediate and personally devastating.",
            "source":       "Medium",
            "published_at": "2024-03-07T16:00:00Z",
            "url":          ""
        },
    ]
