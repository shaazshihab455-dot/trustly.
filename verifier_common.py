#!/usr/bin/env python3
"""
Shared helpers for Fake News Detection verifiers:
- Local .env loader
- Strict out-of-scope guardrails
- Input type detection (claim, article, url, podcast)
- Safe URL & podcast link/RSS/transcript extraction
- Live internet search & fact-check cross-referencing (Google News RSS + Wikipedia + GDELT)
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent

OUT_OF_SCOPE_MESSAGE = (
    "This feature is not available here. "
    "Please enter a news claim, article, or link to verify."
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Common greetings / casual chat / non-claim inputs
GREETINGS_AND_CHAT = {
    "hi", "hii", "hello", "hey", "heya", "yo", "sup", "hola", "namaste",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how r u", "whats up", "what's up", "how is it going",
    "how are you doing", "how do you do", "nice to meet you",
    "who are you", "what are you", "what can you do", "what do you do",
    "help", "help me", "thanks", "thank you", "thx", "ty",
    "bye", "goodbye", "see you", "see ya", "ok", "okay", "cool", "nice", "great",
    "test", "testing", "ping", "hello world", "hi there", "hey there", "hello there",
    "how's it going", "good day", "good evening everyone", "hi everyone",
}

# Utility / conversational / unrelated queries
OUT_OF_SCOPE_PATTERNS = [
    r"^(what|whats|what's)\s+(is\s+)?(the\s+)?(current\s+)?(date|time|day|year|month|weather|temperature|forecast)\b",
    r"^(what|whats|what's)\s+today'?s\s+(date|day|weather|temperature|forecast)\b",
    r"^(what)\s+(day|date|time|month|year)\s+is\s+(it|today)\b",
    r"^(what|how)\s+(is|was|will|looks)\s+(the\s+)?weather\b",
    r"^(how'?s|hows)\s+the\s+weather\b",
    r"^(weather|temperature|forecast)\s+(today|tomorrow|now|in\s+[a-z\s]+)$",
    r"^(tell|say|give)\s+me\s+(a\s+)?(joke|story|riddle|poem|quote|fun\s+fact)\b",
    r"^(write|generate|create|code|debug|fix|build)\s+(a\s+|me\s+)?(python|php|java|javascript|html|css|sql|code|script|essay|poem|email|letter|song)\b",
    r"^(translate|convert|calculate|compute|solve|simplify)\b",
    r"^(my name is|i am|i'm)\s+[a-z\s]{1,30}$",
    r"^(are you|can you|do you|will you)\s+(a\s+|an\s+)?(bot|ai|human|chatgpt|gemini|real|sleep|eat|feel|help|chat|talk)\b",
    r"^(tell me about yourself|introduce yourself|who made you|who created you)\b",
    r"^[\d\s+\-*/().=?^%]+$",
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "been", "be", "have", "has", "had",
    "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "i", "me", "my", "mine", "said",
    "says", "according", "reported", "report", "reports", "news", "article", "claim",
    "about", "into", "over", "after", "before", "during", "under", "between", "through",
    "would", "could", "should", "will", "just", "than", "then", "also", "more", "most",
    "some", "such", "only", "very", "here", "there", "when", "where", "which", "while",
    "who", "whom", "what", "whose", "been", "being", "does", "did", "doing", "each",
    "welcome", "today", "tomorrow", "yesterday", "podcast", "episode", "guest", "host",
    "shocking", "truth", "want", "know", "don't", "dont", "100%", "breaking", "urgent",
}

REPUTABLE_NEWS_NAMES = {
    "reuters", "associated press", "ap news", "bbc", "bbc news", "npr", "pbs",
    "the new york times", "new york times", "the washington post", "washington post",
    "the wall street journal", "wall street journal", "the guardian", "bloomberg",
    "financial times", "al jazeera", "dw", "deutsche welle", "afp", "france 24",
    "nature", "science", "scientific american", "new england journal of medicine",
    "who", "world health organization", "cdc", "nih", "nasa", "esa", "noaa",
    "snopes", "politifact", "factcheck.org", "full fact", "cnn", "cnbc", "abc news",
    "cbs news", "nbc news", "time", "the economist", "usa today", "science news",
}

FACT_CHECK_OUTLETS = {
    "snopes", "politifact", "factcheck.org", "full fact", "reuters fact check",
    "ap fact check", "afp fact check", "lead stories", "checkyourfact", "boom",
    "alt news", "logically facts", "bbc verify",
}

DEBUNK_WORDS = {
    "false", "fake", "hoax", "debunk", "debunked", "misleading", "fabricated",
    "altered", "doctored", "satire", "unfounded", "baseless", "no evidence",
    "not true", "pants on fire", "misinformation", "disinformation", "myth",
    "scam", "inaccurate", "unsubstantiated", "misattributed", "manipulated",
}

PODCAST_HOST_MARKERS = (
    "open.spotify.com/episode",
    "open.spotify.com/show",
    "podcasts.apple.com",
    "podcasts.google.com",
    "anchor.fm",
    "buzzsprout.com",
    "podbean.com",
    "transistor.fm",
    "simplecast.com",
    "megaphone.fm",
    "libsyn.com",
    "soundcloud.com",
    "youtube.com/watch",
    "youtu.be/",
    "overcast.fm",
    "pocketcasts.com",
    "castbox.fm",
    "iheart.com/podcast",
)


def load_local_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env if not already defined in os.environ."""
    target = env_path or (BASE_DIR / ".env")
    if not target.is_file():
        return
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def is_url_like(text: str) -> bool:
    """Return True if the trimmed text looks like an HTTP(S) URL or www domain link."""
    s = text.strip()
    if "\n" in s or " " in s:
        return False
    if re.match(r"^https?://[^\s]+$", s, re.IGNORECASE):
        return True
    if re.match(r"^www\.[a-z0-9\-]+\.[a-z]{2,}(/.*)?$", s, re.IGNORECASE):
        return True
    return False


def normalize_url(raw: str) -> str:
    s = raw.strip()
    if re.match(r"^www\.", s, re.IGNORECASE):
        return "https://" + s
    return s


def extract_domain(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def is_podcast_url(url: str) -> bool:
    lowered = url.lower()
    if any(marker in lowered for marker in PODCAST_HOST_MARKERS):
        return True
    if re.search(r"\.(mp3|m4a|wav|ogg|aac|rss)(\?.*)?$", lowered):
        return True
    if "podcast" in lowered:
        return True
    return False


def is_podcast_transcript(text: str) -> bool:
    if re.search(r"(\[\d{1,2}:\d{2}(?::\d{2})?\]|\b\d{1,2}:\d{2}:\d{2}\b)", text):
        return True
    speaker_lines = re.findall(
        r"(?im)^(host|guest|speaker\s*\d*|interviewer|anchor|moderator|narrator)\s*:",
        text,
    )
    if len(speaker_lines) >= 2:
        return True
    lowered = text.lower()
    if ("podcast" in lowered or "episode" in lowered) and (
        "transcript" in lowered or "host:" in lowered or "guest:" in lowered
    ):
        return True
    return False


def detect_input_type(text: str, requested_type: str = "auto") -> str:
    req = (requested_type or "auto").strip().lower()
    if req in {"claim", "article", "url", "podcast"}:
        return req
    if is_url_like(text):
        return "podcast" if is_podcast_url(text) else "url"
    if is_podcast_transcript(text):
        return "podcast"
    if len(text) > 320 or text.count("\n") >= 2:
        return "article"
    return "claim"


def check_in_scope(raw_text: str) -> bool:
    """Enforce strict out-of-scope guardrails before verification."""
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if not cleaned:
        return False

    if is_url_like(cleaned):
        return True

    lowered = cleaned.lower().strip(" ?!.,;:\"'")
    if lowered in GREETINGS_AND_CHAT:
        return False

    for pattern in OUT_OF_SCOPE_PATTERNS:
        if re.match(pattern, lowered, re.IGNORECASE):
            return False

    words = re.findall(r"[A-Za-z0-9']+", cleaned)
    if len(words) < 2:
        return False

    if len(words) == 2:
        casual_two_word = {
            "hi there", "hey there", "hello there", "good morning", "good night",
            "thank you", "how are", "what's up", "whats up", "who r", "ok thanks",
            "nice job", "well done", "see ya", "good day", "weather today",
            "today's date", "todays date", "current time", "local time",
        }
        if lowered in casual_two_word:
            return False
        if words[0].lower() in {"hi", "hey", "hello", "what", "who", "when", "where", "why", "how"}:
            return False

    if len(words) <= 6 and re.match(
        r"^(what|who|how|when|where)\s+(is|are|was|were|old|tall)\s+(your|you|today|it|the\s+weather|the\s+time|the\s+date)\b",
        lowered,
        re.IGNORECASE,
    ):
        return False

    return True


def is_safe_public_host(hostname: str) -> bool:
    """Prevent SSRF against localhost, loopback, or private network ranges."""
    host = (hostname or "").strip().lower()
    if not host or host in {"localhost", "localhost.localdomain"}:
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)
    except ValueError:
        pass

    try:
        addr_info = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        for entry in addr_info:
            resolved_ip = entry[4][0]
            ip = ipaddress.ip_address(resolved_ip)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
    except OSError:
        return True

    return True


def fetch_url_content(url: str) -> Dict[str, Any]:
    """Fetch and parse text from a web page or podcast/RSS link using requests + BeautifulSoup."""
    normalized = normalize_url(url)
    parsed = urllib.parse.urlparse(normalized)
    domain = extract_domain(normalized)
    slug_words = re.sub(r"[-_/]+", " ", urllib.parse.unquote(parsed.path or "")).strip()

    if parsed.scheme.lower() not in {"http", "https"} or not domain:
        return {
            "fetch_status": "invalid_url",
            "domain": domain,
            "title": "",
            "text": slug_words,
        }

    if not is_safe_public_host(parsed.hostname or ""):
        return {
            "fetch_status": "blocked_local",
            "domain": domain,
            "title": "",
            "text": slug_words,
        }

    try:
        response = requests.get(
            normalized,
            timeout=6,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/xml,application/rss+xml"},
            allow_redirects=True,
        )
        if response.status_code >= 400:
            return {
                "fetch_status": f"http_{response.status_code}",
                "domain": domain,
                "title": "",
                "text": slug_words,
            }

        content_type = (response.headers.get("Content-Type") or "").lower()

        # Handle RSS / podcast XML feeds cleanly
        if "xml" in content_type or response.text.lstrip().startswith("<?xml"):
            try:
                root = ET.fromstring(response.text)
                channel_title = (root.findtext("./channel/title") or "").strip()
                items = root.findall("./channel/item")[:3]
                item_texts: List[str] = []
                for it in items:
                    it_title = (it.findtext("title") or "").strip()
                    it_desc = BeautifulSoup(it.findtext("description") or "", "html.parser").get_text(" ", strip=True)
                    if it_title or it_desc:
                        item_texts.append(f"{it_title}. {it_desc}".strip())
                combined_rss = " ".join(part for part in [channel_title, " ".join(item_texts)] if part).strip()
                return {
                    "fetch_status": "fetched",
                    "domain": domain,
                    "title": channel_title or (items[0].findtext("title") or "" if items else ""),
                    "text": (combined_rss or slug_words)[:4500],
                }
            except ET.ParseError:
                pass

        if "html" not in content_type and "text" not in content_type:
            return {
                "fetch_status": "non_html",
                "domain": domain,
                "title": "",
                "text": slug_words,
            }

        soup = BeautifulSoup(response.text, "html.parser")

        # Extract JSON-LD headline/description before decomposing scripts
        ld_parts: List[str] = []
        for script_tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
            try:
                payload = json.loads(script_tag.string or "")
                nodes = payload if isinstance(payload, list) else [payload]
                for node in nodes:
                    if isinstance(node, dict):
                        for key in ("headline", "name", "description", "articleBody"):
                            val = node.get(key)
                            if isinstance(val, str) and val.strip():
                                ld_parts.append(re.sub(r"\s+", " ", val).strip())
            except Exception:
                pass

        for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
            tag.decompose()

        title = ""
        if soup.title and soup.title.string:
            title = re.sub(r"\s+", " ", soup.title.string).strip()

        og_title = soup.find("meta", attrs={"property": "og:title"})
        if not title and og_title and og_title.get("content"):
            title = str(og_title["content"]).strip()

        desc = ""
        meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", attrs={"property": "og:description"}
        )
        if meta_desc and meta_desc.get("content"):
            desc = str(meta_desc["content"]).strip()

        article_node = soup.find("article") or soup.find("main") or soup.body
        paragraphs: List[str] = []
        if article_node:
            for p in article_node.find_all("p"):
                txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
                if len(txt) >= 35:
                    paragraphs.append(txt)
                if sum(len(x) for x in paragraphs) >= 3500:
                    break

        combined = " ".join(part for part in [title, desc, " ".join(paragraphs), " ".join(ld_parts[:2])] if part).strip()
        if not combined:
            combined = slug_words

        return {
            "fetch_status": "fetched",
            "domain": domain,
            "title": title,
            "text": combined[:4500],
        }
    except Exception:
        return {
            "fetch_status": "offline_or_blocked",
            "domain": domain,
            "title": "",
            "text": slug_words,
        }


def clean_podcast_transcript(text: str) -> str:
    """Strip speaker labels and timestamps so verification focuses on factual claims."""
    cleaned = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", " ", text)
    cleaned = re.sub(
        r"(?im)^\s*(host|guest|speaker\s*\d*|interviewer|anchor|moderator|narrator)\s*:\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_search_terms(text: str, max_terms: int = 8) -> List[str]:
    """Extract informative keywords and named entities for web search queries."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'%-]*", text)
    scored: List[Tuple[int, str]] = []
    seen_lower: Set[str] = set()

    for idx, tok in enumerate(tokens):
        low = tok.lower().strip("'")
        if len(low) < 3 or low in STOPWORDS or low in seen_lower:
            continue
        seen_lower.add(low)

        score = len(low)
        if tok[0].isupper() and idx > 0:
            score += 12
        elif tok[0].isupper():
            score += 5
        if any(ch.isdigit() for ch in tok):
            score += 8
        scored.append((score, tok))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [tok for _, tok in scored[:max_terms]]


def _token_set(text: str) -> Set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]{3,}", text)
        if w.lower() not in STOPWORDS
    }


def _fetch_google_news_rss(query: str, max_items: int = 10) -> List[Dict[str, str]]:
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        resp = requests.get(url, timeout=6, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200 or not resp.text.strip():
            return []
        root = ET.fromstring(resp.text)
        results: List[Dict[str, str]] = []
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source_name = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
            if title:
                results.append({
                    "title": title,
                    "source": source_name,
                    "link": link,
                    "pub_date": pub_date,
                })
        return results
    except Exception:
        return []


def _fetch_wikipedia_search(query: str, max_items: int = 3) -> List[Dict[str, str]]:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": str(max_items),
        "utf8": "1",
    }
    try:
        resp = requests.get(url, params=params, timeout=5, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200:
            return []
        data = resp.json()
        items = data.get("query", {}).get("search", [])
        results: List[Dict[str, str]] = []
        for it in items:
            title = str(it.get("title") or "").strip()
            raw_snippet = str(it.get("snippet") or "")
            snippet = re.sub(r"<[^>]+>", "", raw_snippet).strip()
            if title:
                page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                results.append({
                    "title": title,
                    "snippet": snippet,
                    "link": page_url,
                })
        return results
    except Exception:
        return []


def _fetch_gdelt_fast(query: str, max_records: int = 12) -> List[Dict[str, Any]]:
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(max_records),
        "sort": "datedesc",
    }
    try:
        resp = requests.get(url, params=params, timeout=3.5, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200:
            return []
        return resp.json().get("articles", []) or []
    except Exception:
        return []


def gather_live_evidence(analysis_text: str) -> Dict[str, Any]:
    """
    Cross-reference claim terms against live Google News RSS, fact-check sites,
    Wikipedia, and GDELT in parallel.
    """
    terms = extract_search_terms(analysis_text, max_terms=7)
    if not terms:
        return {
            "available": False,
            "terms": [],
            "news_matches": [],
            "fact_checks": [],
            "wikipedia": [],
            "gdelt_count": 0,
            "reputable_sources": [],
            "debunk_hits": [],
        }

    base_query = " ".join(terms[:6])
    fact_query = (
        f"{' '.join(terms[:5])} "
        '(fact check OR snopes OR politifact OR factcheck.org OR "reuters fact check" OR debunked OR hoax)'
    )
    wiki_query = " ".join(terms[:5])
    gdelt_query = " ".join(terms[:4])

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_news = pool.submit(_fetch_google_news_rss, base_query, 12)
        f_fact = pool.submit(_fetch_google_news_rss, fact_query, 8)
        f_wiki = pool.submit(_fetch_wikipedia_search, wiki_query, 3)
        f_gdelt = pool.submit(_fetch_gdelt_fast, gdelt_query, 12)

        raw_news = f_news.result()
        raw_fact = f_fact.result()
        raw_wiki = f_wiki.result()
        raw_gdelt = f_gdelt.result()

    claim_tokens = _token_set(analysis_text)
    min_overlap = 1 if len(claim_tokens) <= 4 else 2

    news_matches: List[Dict[str, Any]] = []
    reputable_sources: Set[str] = set()
    for item in raw_news:
        title_tokens = _token_set(item["title"])
        overlap = len(claim_tokens & title_tokens)
        if overlap >= min_overlap:
            src_low = item["source"].lower()
            is_rep = any(rep in src_low for rep in REPUTABLE_NEWS_NAMES)
            if is_rep and item["source"]:
                reputable_sources.add(item["source"])
            news_matches.append({**item, "overlap": overlap, "reputable": is_rep})

    fact_checks: List[Dict[str, Any]] = []
    debunk_hits: List[Dict[str, Any]] = []
    fc_min_overlap = 1 if len(claim_tokens) <= 3 else 2
    for item in raw_fact:
        title_low = item["title"].lower()
        src_low = item["source"].lower()
        title_tokens = _token_set(item["title"])
        overlap = len(claim_tokens & title_tokens)
        is_fc_outlet = any(fc in src_low or fc in title_low for fc in FACT_CHECK_OUTLETS)
        has_debunk_word = any(w in title_low for w in DEBUNK_WORDS)
        has_fc_label = "fact check" in title_low or "fact-check" in title_low
        if overlap >= fc_min_overlap and (is_fc_outlet or has_fc_label or (has_debunk_word and overlap >= 2)):
            entry = {
                **item,
                "overlap": overlap,
                "is_fc_outlet": is_fc_outlet,
                "has_debunk_word": has_debunk_word,
            }
            fact_checks.append(entry)
            if has_debunk_word:
                debunk_hits.append(entry)

    # Also inspect general news hits for explicit fact-check / debunk headlines
    for item in news_matches:
        title_low = item["title"].lower()
        if "fact check" in title_low or "fact-check" in title_low or any(w in title_low for w in ("false claim", "debunked", "hoax", "misleading")):
            if not any(fc["title"] == item["title"] for fc in fact_checks):
                entry = {
                    **item,
                    "is_fc_outlet": item["reputable"],
                    "has_debunk_word": any(w in title_low for w in DEBUNK_WORDS),
                }
                fact_checks.append(entry)
                if entry["has_debunk_word"]:
                    debunk_hits.append(entry)

    news_matches.sort(key=lambda x: (x["reputable"], x["overlap"]), reverse=True)
    fact_checks.sort(key=lambda x: (x["has_debunk_word"], x["is_fc_outlet"], x["overlap"]), reverse=True)

    available = bool(raw_news or raw_fact or raw_wiki or raw_gdelt)
    return {
        "available": available,
        "terms": terms,
        "news_matches": news_matches[:8],
        "fact_checks": fact_checks[:6],
        "wikipedia": raw_wiki[:3],
        "gdelt_count": len(raw_gdelt),
        "reputable_sources": sorted(reputable_sources),
        "debunk_hits": debunk_hits[:5],
    }
