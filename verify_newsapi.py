#!/usr/bin/env python3
"""
NewsAPI-enhanced verification module.
Uses NewsAPI.org to cross-reference claims against 80k+ news sources.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "AQ.Ab8RN6KRkXPY591TYhybpzlSJMTML4vYwe_7aN5yGRRdt65izA")
NEWSAPI_BASE = "https://newsapi.org/v2"

HEADERS = {
    "User-Agent": "FakeNewsDetector/1.0 (+https://github.com/your-repo)",
    "Accept": "application/json",
}

def extract_key_terms(text: str, max_terms: int = 7) -> List[str]:
    """Extract searchable key terms from claim/article text."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "as", "is", "was", "are", "were", "been", "be", "have", "has", "had",
        "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our",
        "you", "your", "he", "him", "his", "she", "her", "i", "me", "my", "mine", "said",
        "says", "according", "reported", "report", "reports", "news", "article", "claim",
        "breaking", "urgent", "alert", "shocking", "miracle", "cure", "secret", "hidden",
    }
    words = [w for w in text.split() if len(w) > 3 and w not in stopwords]
    scored = []
    for w in words:
        score = len(w)
        if w[0].isupper():
            score += 10
        if w.isdigit() or any(c.isdigit() for c in w):
            score += 5
        scored.append((score, w))
    scored.sort(reverse=True)
    seen = set()
    result = []
    for _, w in scored:
        if w not in seen:
            seen.add(w)
            result.append(w)
        if len(result) >= max_terms:
            break
    return result


def search_newsapi_articles(query: str, hours_back: int = 72, max_results: int = 20) -> List[Dict[str, Any]]:
    """Search NewsAPI for recent articles matching query."""
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(hours=hours_back)
    params = {
        "q": query,
        "from": start_date.strftime("%Y-%m-%d"),
        "to": end_date.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": str(max_results),
        "apiKey": NEWSAPI_KEY,
    }
    url = f"{NEWSAPI_BASE}/everything?{urllib.parse.urlencode(params)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return data.get("articles", [])
    except Exception:
        return []


def search_newsapi_top_headlines(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """Search top headlines for query."""
    params = {
        "q": query,
        "language": "en",
        "pageSize": str(max_results),
        "apiKey": NEWSAPI_KEY,
    }
    url = f"{NEWSAPI_BASE}/top-headlines?{urllib.parse.urlencode(params)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return data.get("articles", [])
    except Exception:
        return []


def analyze_coverage(articles: List[Dict[str, Any]], query_terms: List[str]) -> Dict[str, Any]:
    """Analyze article coverage for consensus signals."""
    if not articles:
        return {
            "article_count": 0,
            "unique_sources": 0,
            "unique_domains": 0,
            "sources": [],
            "domains": [],
            "consensus_signal": "no_coverage",
        }

    sources = set()
    domains = set()
    for a in articles:
        source = a.get("source", {}).get("name", "").strip()
        if source:
            sources.add(source)
        url = a.get("url", "")
        if url:
            try:
                domain = urllib.parse.urlparse(url).netloc.lower().replace("www.", "")
                domains.add(domain)
            except Exception:
                pass

    article_count = len(articles)
    unique_sources = len(sources)
    unique_domains = len(domains)

    if article_count >= 15 and unique_sources >= 8:
        consensus = "strong_consensus"
    elif article_count >= 8 and unique_sources >= 5:
        consensus = "moderate_consensus"
    elif article_count >= 3 and unique_sources >= 2:
        consensus = "limited_coverage"
    elif article_count >= 1:
        consensus = "single_source"
    else:
        consensus = "no_coverage"

    return {
        "article_count": article_count,
        "unique_sources": unique_sources,
        "unique_domains": unique_domains,
        "sources": sorted(sources)[:10],
        "domains": sorted(domains)[:10],
        "consensus_signal": consensus,
    }


def verify_with_newsapi(claim_text: str) -> Dict[str, Any]:
    """Main entry: cross-reference claim against NewsAPI."""
    terms = extract_key_terms(claim_text)
    if not terms:
        return {"status": "no_terms", "message": "Could not extract searchable terms"}

    query = " ".join(terms[:5])
    articles = search_newsapi_articles(query, hours_back=72, max_results=25)
    headlines = search_newsapi_top_headlines(query, max_results=10)
    
    # Combine and deduplicate by URL
    seen_urls = set()
    all_articles = []
    for a in articles + headlines:
        url = a.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            all_articles.append(a)

    analysis = analyze_coverage(all_articles, terms)

    # Build source list for suggestions
    sources = []
    for a in all_articles[:5]:
        title = a.get("title", "Untitled")
        url = a.get("url", "")
        source = a.get("source", {}).get("name", "")
        if url:
            sources.append(f"{title} ({source})")

    return {
        "status": "ok",
        "query_used": query,
        "key_terms": terms,
        "coverage": analysis,
        "recent_articles": sources,
        "total_results": len(all_articles),
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="NewsAPI cross-reference for claim verification")
    parser.add_argument("--text", type=str, required=True, help="Claim or article text to verify")
    parser.add_argument("--hours", type=int, default=72, help="Hours back to search")
    args = parser.parse_args()

    result = verify_with_newsapi(args.text)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())