"""
Prompt templates for the Fake News Lineage Tracker.
Each function returns a ready-to-use prompt string.
"""


def drift_analysis_prompt(original_claim: str, articles: list) -> str:
    """
    Ask the LLM to analyze how the story drifted across all sources.
    Used for the overall lineage summary.
    """
    articles_text = "\n\n".join([
        f"Source: {a.get('source', 'Unknown')}\n"
        f"Title: {a.get('title', '')}\n"
        f"Content: {a.get('content', a.get('description', ''))[:300]}\n"
        f"Drift: {a.get('drift_percent', '?')}% ({a.get('drift_label', '')})"
        for a in articles
    ])

    return f"""You are a media analyst specializing in misinformation research.

Original claim:
"{original_claim}"

Below are related articles found across different news sources, with their semantic drift scores:

{articles_text}

Your task:
1. Identify the KEY FACTS in the original claim
2. For each article, explain in one sentence how it changed/distorted those facts
3. Identify the TURNING POINT — which source first introduced major distortion
4. Write a 2-3 sentence overall summary of how this story mutated

Respond in this exact format:
TURNING POINT: [source name]
PATTERN: [how the distortion pattern evolved — one sentence]
SUMMARY: [2-3 sentence overall analysis]
"""


def single_article_prompt(original_claim: str, article: dict) -> str:
    """
    Ask the LLM to explain why a specific article is distorted.
    Used for the "explain this" detail view.
    """
    return f"""You are a fact-checking assistant.

Original claim: "{original_claim}"

Article from {article.get('source', 'Unknown')}:
Title: {article.get('title', '')}
Content: {article.get('content', article.get('description', ''))[:400]}
Semantic drift score: {article.get('drift_percent', '?')}%

In 2-3 sentences, explain:
- What specific facts were changed, exaggerated, or omitted
- Whether this appears to be intentional sensationalism or just imprecise reporting

Be direct and specific. Do not use bullet points.
"""


def headline_verdict_prompt(original_claim: str, article: dict) -> str:
    """
    One-line verdict: is this article faithfully reporting or distorting?
    Returns a single short verdict string.
    """
    return f"""Original: "{original_claim}"
Headline: "{article.get('title', '')}"
Drift: {article.get('drift_percent', 0)}%

In exactly one sentence (max 20 words), give a verdict on whether this headline faithfully represents the original or distorts it. Start with either FAITHFUL, ALTERED, or DISTORTED."""


def faqs_answer_prompt(question: str, context_articles: list) -> str:
    """
    Standard RAG prompt — answer a question using retrieved context.
    Matches the FAQ retrieval use case from your original project.
    """
    context = "\n\n".join([
        f"[{i+1}] {a.get('title', '')}: {a.get('content', a.get('answer', a.get('description', '')))[:300]}"
        for i, a in enumerate(context_articles)
    ])

    return f"""You are a helpful assistant. Answer the question below using ONLY the context provided.
If the context does not contain enough information, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer clearly and concisely in 2-4 sentences. Cite which context item(s) you used by number.
"""
