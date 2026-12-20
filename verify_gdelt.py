#!/usr/bin/env python3
"""
GDELT-enhanced verification module.
Uses GDELT 2.0 API to cross-reference claims against global news coverage.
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

GDELT_API_KEY = os.getenv("GDELT_API_KEY", "gdelt_sk_8ad23d88facdef979bc4c69d0b67f3fb10dc352c9580aab66dc1a9d388e29ae0")
GDELT_BASE = "https://api.gdeltproject.org/api/v2"

HEADERS = {
    "User-Agent": "FakeNewsDetector/1.0 (+https://github.com/your-repo)",
    "Accept": "application/json",
}

def extract_key_terms(text: str, max_terms: int = 8) -> List[str]:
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
    # Prefer capitalized words (entities) and longer terms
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


def search_gdelt_articles(query: str, hours_back: int = 72, max_records: int = 20) -> List[Dict[str, Any]]:
    """Search GDELT for recent articles matching query."""
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(hours=hours_back)
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(max_records),
        "startdatetime": start_date.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end_date.strftime("%Y%m%d%H%M%S"),
        "sort": "datedesc",
    }
    url = f"{GDELT_BASE}/doc/doc?{urllib.parse.urlencode(params)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return data.get("articles", [])
    except Exception:
        return []


def search_gdelt_timeline(query: str, hours_back: int = 168) -> Dict[str, Any]:
    """Get timeline volume for query (mentions over time)."""
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(hours=hours_back)
    params = {
        "query": query,
        "mode": "timelinevol",
        "format": "json",
        "startdatetime": start_date.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end_date.strftime("%Y%m%d%H%M%S"),
    }
    url = f"{GDELT_BASE}/doc/doc?{urllib.parse.urlencode(params)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return {}
        return resp.json()
    except Exception:
        return {}


def analyze_coverage(articles: List[Dict[str, Any]], query_terms: List[str]) -> Dict[str, Any]:
    """Analyze article coverage for consensus signals."""
    if not articles:
        return {
            "article_count": 0,
            "unique_sources": 0,
            "avg_tone": 0.0,
            "languages": [],
            "domains": [],
            "consensus_signal": "no_coverage",
        }

    domains = set()
    languages = set()
    tones = []
    for a in articles:
        domain = a.get("domain", "").lower()
        if domain:
            domains.add(domain)
        lang = a.get("language", "").lower()
        if lang:
            languages.add(lang)
        tone = a.get("tone")
        if tone is not None:
            try:
                tones.append(float(tone))
            except (ValueError, TypeError):
                pass

    # Heuristic: high source diversity + consistent tone = stronger signal
    unique_sources = len(domains)
    article_count = len(articles)
    avg_tone = sum(tones) / len(tones) if tones else 0.0

    if article_count >= 10 and unique_sources >= 5:
        consensus = "strong_consensus" if abs(avg_tone) < 5 else "polarized_coverage"
    elif article_count >= 5 and unique_sources >= 3:
        consensus = "moderate_consensus"
    elif article_count >= 2:
        consensus = "limited_coverage"
    else:
        consensus = "single_source"

    return {
        "article_count": article_count,
        "unique_sources": unique_sources,
        "avg_tone": round(avg_tone, 2),
        "languages": sorted(languages),
        "domains": sorted(domains)[:10],
        "consensus_signal": consensus,
    }


def verify_with_gdelt(claim_text: str) -> Dict[str, Any]:
    """Main entry: cross-reference claim against GDELT."""
    terms = extract_key_terms(claim_text)
    if not terms:
        return {"status": "no_terms", "message": "Could not extract searchable terms"}

    query = " ".join(terms[:6])
    articles = search_gdelt_articles(query, hours_back=72, max_records=25)
    timeline = search_gdelt_timeline(query, hours_back=168)
    analysis = analyze_coverage(articles, terms)

    # Build source list for suggestions
    sources = []
    for a in articles[:5]:
        title = a.get("title", "Untitled")
        url = a.get("url", "")
        domain = a.get("domain", "")
        if url:
            sources.append(f"{title} ({domain})")

    return {
        "status": "ok",
        "query_used": query,
        "key_terms": terms,
        "coverage": analysis,
        "recent_articles": sources,
        "timeline_available": bool(timeline),
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="GDELT cross-reference for claim verification")
    parser.add_argument("--text", type=str, required=True, help="Claim or article text to verify")
    parser.add_argument("--hours", type=int, default=72, help="Hours back to search")
    args = parser.parse_args()

    result = verify_with_gdelt(args.text)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())