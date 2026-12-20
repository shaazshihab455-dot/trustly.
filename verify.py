#!/usr/bin/env python3
"""
Hybrid Live Search + Fact-Check + Local ML Fake News Verification Engine.
Called from PHP via shell_exec() or directly from the command line.

Cross-references claims, articles, URLs, and podcast links/transcripts against:
  1. Live Google News RSS, targeted fact-check archives, Wikipedia, and GDELT
  2. Local TF-IDF + Logistic Regression ML model (model.pkl / vectorizer.pkl)
  3. Logical and linguistic credibility heuristics
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib

from verifier_common import (
    OUT_OF_SCOPE_MESSAGE,
    check_in_scope,
    clean_podcast_transcript,
    detect_input_type,
    fetch_url_content,
    gather_live_evidence,
    is_url_like,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

REPUTABLE_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "pbs.org", "nytimes.com", "washingtonpost.com", "wsj.com", "theguardian.com",
    "economist.com", "nature.com", "science.org", "who.int", "cdc.gov",
    "nih.gov", "nasa.gov", "europa.eu", "un.org", "snopes.com",
    "politifact.com", "factcheck.org", "fullfact.org", "afp.com",
    "bloomberg.com", "ft.com", "aljazeera.com", "dw.com", "nejm.org",
}

SATIRE_OR_LOW_TRUST_DOMAINS = {
    "theonion.com", "babylonbee.com", "clickhole.com", "worldnewsdailyreport.com",
    "nationalreport.net", "empirenews.net", "waterfordwhispersnews.com",
    "weeklyworldnews.com", "beforeitsnews.com", "naturalnews.com",
}

COMMON_ACRONYMS = {
    "WHO", "NASA", "CDC", "NIH", "BBC", "CNN", "NPR", "PBS", "AFP", "UN", "EU",
    "US", "USA", "UK", "AI", "GDP", "IMF", "WTO", "FBI", "CIA", "FDA", "NOAA",
    "UNESCO", "UNICEF", "NATO", "OPEC", "COVID", "DNA", "RNA", "GPS", "CEO",
}

SENSATIONAL_PHRASES = [
    "shocking truth", "miracle cure", "100% cure", "cures all", "prevents all",
    "eliminates all", "doctors don't want", "doctors hate", "big pharma",
    "they don't want you to know", "mainstream media won't tell",
    "mainstream media refuses", "banned video", "censored report",
    "wake up", "open your eyes", "bombshell", "exposed", "you won't believe",
    "mind control", "microchip", "nanobots", "tracking chip", "chemtrails",
    "flat earth", "earth is flat", "hoax", "secret pact", "leaked proof",
    "secretly replaced", "turn into toxic poison", "faked in a studio",
]

CHAIN_MESSAGE_PHRASES = [
    "forward this", "forward to everyone", "send to 10 friends",
    "send to 20 contacts", "share before deleted", "share immediately",
    "share before banned", "copy and paste", "as received", "urgent alert",
    "urgent warning", "urgent health alert", "boycott immediately",
]

ATTRIBUTION_PHRASES = [
    "according to", "researchers", "peer-reviewed", "study published",
    "study finds", "official statement", "spokesperson", "data from",
    "reported by", "statistics", "university of", "ministry of",
    "department of", "journal of", "survey", "announced", "confirmed",
    "clinical trial", "records show", "report found",
]


def match_domain_set(domain: str, domain_set: set[str]) -> str | None:
    for candidate in domain_set:
        if domain == candidate or domain.endswith("." + candidate):
            return candidate
    return None


def compute_ml_probability(text: str) -> Tuple[float | None, str]:
    """Return probability (0.0 to 1.0) that text matches credible news reporting style."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        return None, "Local ML model files not found; using live search and heuristics."

    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        features = vectorizer.transform([text])
        probs = model.predict_proba(features)[0]
        classes = list(model.classes_)
        real_idx = classes.index(1) if 1 in classes else len(classes) - 1
        return float(probs[real_idx]), ""
    except Exception as exc:
        return None, f"Could not load local ML model ({exc}); using live search and heuristics."


def evaluate_heuristics(text: str, domain: str = "") -> Dict[str, Any]:
    """Evaluate logical and linguistic credibility signals."""
    lowered = text.lower()
    delta = 0.0
    red_flags: List[str] = []
    positive_signals: List[str] = []

    excl_count = text.count("!")
    if excl_count >= 3 or "!!" in text or "?!" in text:
        delta -= 16
        red_flags.append("excessive exclamation marks")
    elif excl_count == 2:
        delta -= 10
        red_flags.append("multiple exclamation marks")
    elif excl_count == 1:
        delta -= 4

    caps_words = [
        w for w in re.findall(r"\b[A-Z]{4,}\b", text)
        if w not in COMMON_ACRONYMS
    ]
    if len(caps_words) >= 3:
        delta -= 15
        red_flags.append("heavy ALL-CAPS emphasis")
    elif len(caps_words) >= 1:
        delta -= 7
        red_flags.append("ALL-CAPS sensational emphasis")

    matched_sensational = [p for p in SENSATIONAL_PHRASES if p in lowered]
    if matched_sensational:
        penalty = min(30, 14 + (len(matched_sensational) - 1) * 8)
        delta -= penalty
        red_flags.append("sensationalist or conspiracy wording (" + ", ".join(matched_sensational[:2]) + ")")

    matched_chain = [p for p in CHAIN_MESSAGE_PHRASES if p in lowered]
    if matched_chain:
        penalty = min(26, 15 + (len(matched_chain) - 1) * 6)
        delta -= penalty
        red_flags.append("chain-message forwarding cues (" + ", ".join(matched_chain[:2]) + ")")

    if re.search(
        r"\b(100%|all cancer|all viruses|every disease|never existed|completely false|guaranteed cure|earth is (actually )?flat)\b",
        lowered,
    ):
        delta -= 16
        red_flags.append("sweeping absolute claim lacking verifiable evidence")

    reputable_match = match_domain_set(domain, REPUTABLE_DOMAINS) if domain else None
    satire_match = match_domain_set(domain, SATIRE_OR_LOW_TRUST_DOMAINS) if domain else None

    if satire_match:
        delta -= 28
        red_flags.append(f"known satire or low-trust domain ({satire_match})")
    elif reputable_match:
        delta += 20
        positive_signals.append(f"established news/institutional domain ({reputable_match})")

    matched_attr = [p for p in ATTRIBUTION_PHRASES if p in lowered]
    if matched_attr:
        delta += min(16, 8 + len(matched_attr) * 3)
        positive_signals.append("source attribution or reporting phrasing")

    has_numbers_or_dates = bool(
        re.search(
            r"\b(\d+(?:\.\d+)?\s*(?:%|percent)|(?:19|20)\d{2}|monday|tuesday|wednesday|thursday|friday|january|february|march|april|may|june|july|august|september|october|november|december)\b",
            lowered,
        )
    )
    if has_numbers_or_dates and not matched_sensational:
        delta += 6
        positive_signals.append("specific figures or timeline details")

    word_count = len(re.findall(r"[A-Za-z0-9']+", text))
    if excl_count == 0 and len(caps_words) == 0 and not matched_sensational and not matched_chain and word_count >= 8:
        delta += 6
        positive_signals.append("measured, non-sensational tone")

    return {
        "delta": delta,
        "red_flags": red_flags,
        "positive_signals": positive_signals,
    }


def apply_live_evidence_adjustment(
    base_score: float,
    live: Dict[str, Any],
    red_flags: List[str],
) -> Tuple[int, List[str]]:
    """Adjust base ML+heuristic score using live fact-checks, reputable news, and Wikipedia."""
    if not live.get("available"):
        return int(round(max(0.0, min(100.0, base_score)))), []

    score = base_score
    notes: List[str] = []

    debunk_hits = live.get("debunk_hits") or []
    fact_checks = live.get("fact_checks") or []
    reputable_sources = live.get("reputable_sources") or []
    news_matches = live.get("news_matches") or []
    wiki_hits = live.get("wikipedia") or []
    gdelt_count = int(live.get("gdelt_count") or 0)

    # Non-debunk news matches from reputable outlets
    corroborating_news = [
        item for item in news_matches
        if item.get("reputable") and not any(d["title"] == item["title"] for d in debunk_hits)
    ]

    if debunk_hits:
        penalty = min(38.0, 22.0 + (len(debunk_hits) - 1) * 7.0)
        score -= penalty
        top_debunk = debunk_hits[0]["title"]
        notes.append(f"Live fact-check search surfaced debunk/false-claim coverage (\"{top_debunk[:95]}\")")
    elif fact_checks:
        notes.append(f"Related fact-check coverage found ({len(fact_checks)} item(s))")

    if len(reputable_sources) >= 3 and len(corroborating_news) >= 3 and not debunk_hits and not red_flags:
        score += 18.0
        notes.append(
            f"Live news search found corroboration across {len(reputable_sources)} reputable outlets "
            f"({', '.join(reputable_sources[:3])})"
        )
    elif len(corroborating_news) >= 1 and not debunk_hits:
        boost = 10.0 if not red_flags else 4.0
        score += boost
        sample_src = corroborating_news[0].get("source") or "news outlets"
        notes.append(f"Live news search found {len(news_matches)} matching report(s), including {sample_src}")
    elif not news_matches and not wiki_hits:
        score -= 6.0
        notes.append("Live news search returned no matching reports from major outlets")

    if wiki_hits and not debunk_hits:
        score += 4.0
        notes.append(f"Reference background available on Wikipedia ({wiki_hits[0]['title']})")

    if gdelt_count >= 5 and not debunk_hits:
        score += 4.0
        notes.append(f"GDELT global index returned {gdelt_count} recent related articles")

    return int(round(max(0.0, min(100.0, score)))), notes


def build_suggestions(
    text: str,
    domain: str,
    input_type: str,
    red_flags: List[str],
    live: Dict[str, Any],
) -> List[str]:
    """Generate actionable credible sources and external fact-check possibilities."""
    suggestions: List[str] = []
    seen = set()

    def add_tip(tip: str) -> None:
        clean = tip.strip()
        if clean and clean not in seen:
            seen.add(clean)
            suggestions.append(clean)

    # 1. Surface actual live fact-check hits first
    for fc in (live.get("fact_checks") or [])[:2]:
        src = f" [{fc['source']}]" if fc.get("source") else ""
        link = f" ({fc['link']})" if fc.get("link") else ""
        add_tip(f"Fact-check match{src}: {fc['title']}{link}")

    # 2. Surface actual live reputable news coverage
    for item in (live.get("news_matches") or [])[:2]:
        if item.get("reputable") or len(suggestions) < 2:
            src = f" [{item['source']}]" if item.get("source") else ""
            link = f" ({item['link']})" if item.get("link") else ""
            add_tip(f"News coverage{src}: {item['title']}{link}")

    # 3. Surface Wikipedia background if present
    for w in (live.get("wikipedia") or [])[:1]:
        add_tip(f"Background reference: Wikipedia — {w['title']} ({w['link']})")

    # 4. Direct fact-check search links tailored to the claim terms
    terms = live.get("terms") or []
    if terms:
        query_q = urllib.parse.quote(" ".join(terms[:5]))
        add_tip(f"Search Google Fact Check Explorer: https://toolbox.google.com/factcheck/explorer/search/{query_q}")
        add_tip(f"Search Snopes archive: https://www.snopes.com/?s={query_q}")

    # 5. Domain-specific guidance fallback
    lowered = text.lower()
    if any(k in lowered for k in ("vaccine", "virus", "cancer", "diabetes", "cure", "medicine", "health", "hospital", "doctor", "disease")):
        add_tip("Verify medical or health claims on WHO (https://www.who.int) or CDC (https://www.cdc.gov).")
    elif any(k in lowered for k in ("nasa", "climate", "earth", "space", "planet", "study", "scientist", "research")):
        add_tip("Cross-check science claims with NASA (https://www.nasa.gov) or Nature (https://www.nature.com).")
    else:
        add_tip("Cross-check major claims against Reuters (https://www.reuters.com) and AP News (https://apnews.com).")

    if input_type == "url" and domain:
        add_tip(f"Inspect {domain}'s editorial standards and check if independent wire services corroborate the article.")
    elif red_flags:
        add_tip("Treat sensational phrasing, urgent forwarding prompts, or sweeping absolutes as red flags until verified by primary sources.")

    return suggestions[:6]


def analyze_submission(raw_text: str, requested_type: str = "auto") -> Dict[str, Any]:
    """Run full verification pipeline and return structured JSON payload."""
    if not check_in_scope(raw_text):
        return {
            "status": "out_of_scope",
            "accuracy_score": 0,
            "explanation": OUT_OF_SCOPE_MESSAGE,
            "suggestions": [],
        }

    detected_type = detect_input_type(raw_text, requested_type)
    domain = ""
    context_note = ""
    analysis_text = raw_text.strip()

    if is_url_like(raw_text):
        url_info = fetch_url_content(raw_text)
        domain = url_info["domain"]
        fetch_status = url_info["fetch_status"]
        extracted = url_info["text"].strip()

        if fetch_status == "fetched" and extracted:
            analysis_text = extracted
            title_preview = url_info["title"]
            label = "podcast/media link" if detected_type == "podcast" else "web page"
            if title_preview:
                context_note = f"Fetched {label} content from {domain} (\"{title_preview[:90]}\")."
            else:
                context_note = f"Fetched {label} content from {domain}."
        else:
            analysis_text = f"{domain} {extracted}".strip() or raw_text.strip()
            context_note = (
                f"Live fetching from {domain or 'the URL'} returned {fetch_status}; "
                "evaluated using URL domain/slug cues and live search cross-referencing."
            )
    elif detected_type == "podcast":
        analysis_text = clean_podcast_transcript(raw_text)
        context_note = "Extracted spoken claims from podcast transcript."

    ml_prob, ml_warning = compute_ml_probability(analysis_text)
    heur = evaluate_heuristics(analysis_text, domain=domain)
    search_focus_text = analysis_text[:600]
    live = gather_live_evidence(search_focus_text)

    if ml_prob is not None:
        ml_score = ml_prob * 100.0
        heuristic_score = max(0.0, min(100.0, 50.0 + heur["delta"]))
        base_score = (0.45 * ml_score) + (0.55 * heuristic_score)
    else:
        base_score = 50.0 + heur["delta"]

    accuracy_score, live_notes = apply_live_evidence_adjustment(base_score, live, heur["red_flags"])

    parts: List[str] = []
    if context_note:
        parts.append(context_note)

    if accuracy_score >= 70:
        parts.append("Evidence and tone indicate a higher likelihood of accuracy.")
    elif accuracy_score >= 45:
        parts.append("Signals are mixed or require direct primary-source confirmation before trusting.")
    else:
        parts.append("Strong misinformation indicators or contradicting fact-check signals were detected.")

    if live_notes:
        parts.append(" ".join(live_notes) + ".")
    elif not live.get("available"):
        parts.append("Live internet search was unreachable; score reflects local ML and logical heuristics.")

    if heur["positive_signals"]:
        parts.append("Credibility cues: " + "; ".join(heur["positive_signals"]) + ".")
    if heur["red_flags"]:
        parts.append("Risk signals: " + "; ".join(heur["red_flags"]) + ".")

    if ml_prob is not None:
        parts.append(f"Local ML classifier estimated {round(ml_prob * 100)}% reporting-style match.")
    elif ml_warning:
        parts.append(ml_warning)

    suggestions = build_suggestions(analysis_text, domain, detected_type, heur["red_flags"], live)
    engine_name = "live_search_ml" if live.get("available") else "offline_ml_heuristics"

    return {
        "status": "ok",
        "input_type": detected_type,
        "engine": engine_name,
        "accuracy_score": accuracy_score,
        "explanation": " ".join(parts),
        "suggestions": suggestions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Search + ML Fake News Verification Engine")
    parser.add_argument("--file", type=Path, default=None, help="Path to UTF-8 text file containing submission.")
    parser.add_argument("--text", type=str, default=None, help="Direct claim/article/URL text.")
    parser.add_argument("--type", type=str, default="auto", help="Optional input type hint.")
    args = parser.parse_args()

    if args.file is not None:
        try:
            raw_input = args.file.read_text(encoding="utf-8")
        except Exception as exc:
            print(json.dumps({
                "status": "error",
                "accuracy_score": 0,
                "explanation": f"Failed to read input file: {exc}",
                "suggestions": [],
            }))
            return 1
    elif args.text is not None:
        raw_input = args.text
    else:
        raw_input = sys.stdin.read()

    result = analyze_submission(raw_input, args.type)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
