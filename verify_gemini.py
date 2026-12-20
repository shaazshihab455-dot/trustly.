#!/usr/bin/env python3
"""
Gemini API Fake News Verification Engine with Google Search Grounding.
Called from PHP via shell_exec() or directly from the command line.

Uses the Gemini REST API (`generateContent` with `google_search` tool) so it
works cleanly without deprecated SDK warnings or version mismatches.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests

from verifier_common import (
    OUT_OF_SCOPE_MESSAGE,
    check_in_scope,
    clean_podcast_transcript,
    detect_input_type,
    fetch_url_content,
    gather_live_evidence,
    is_url_like,
    load_local_env,
)

load_local_env()

GEMINI_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def extract_grounding_sources(payload: Dict[str, Any]) -> List[str]:
    """Pull cited source titles and URLs from Gemini groundingMetadata."""
    sources: List[str] = []
    seen_uris = set()
    try:
        candidates = payload.get("candidates") or []
        for cand in candidates:
            gm = cand.get("groundingMetadata") or cand.get("grounding_metadata") or {}
            chunks = gm.get("groundingChunks") or gm.get("grounding_chunks") or []
            for chunk in chunks:
                web = chunk.get("web") or {}
                uri = (web.get("uri") or "").strip()
                title = (web.get("title") or uri).strip()
                if uri and uri not in seen_uris:
                    seen_uris.add(uri)
                    sources.append(f"{title} ({uri})" if title and title != uri else uri)
    except Exception:
        pass
    return sources[:6]


def _extract_response_text(payload: Dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [str(part.get("text")) for part in parts if isinstance(part, dict) and part.get("text")]
    return "\n".join(texts).strip()


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    trimmed = raw_text.strip()
    trimmed = re.sub(r"^```(?:json)?\s*", "", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(r"\s*```$", "", trimmed)
    try:
        data = json.loads(trimmed)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start = trimmed.find("{")
    end = trimmed.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(trimmed[start:end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


def _prepare_submission(raw_text: str, requested_type: str) -> Dict[str, str]:
    detected_type = detect_input_type(raw_text, requested_type)
    cleaned_input = raw_text.strip()
    context_note = ""

    if is_url_like(cleaned_input):
        url_info = fetch_url_content(cleaned_input)
        domain = url_info.get("domain", "")
        title = url_info.get("title", "")
        extracted = url_info.get("text", "").strip()
        if url_info.get("fetch_status") == "fetched" and extracted:
            context_note = f"Fetched content from {domain}" + (f' ("{title[:90]}")' if title else "")
            submission_body = (
                f"Submitted URL: {cleaned_input}\n"
                f"Page Title: {title}\n"
                f"Extracted Content:\n{extracted[:3500]}"
            )
        else:
            submission_body = f"Submitted URL: {cleaned_input} (live fetch status: {url_info.get('fetch_status')})"
    elif detected_type == "podcast":
        submission_body = clean_podcast_transcript(cleaned_input)[:4000]
    else:
        submission_body = cleaned_input[:4000]

    return {
        "detected_type": detected_type,
        "submission_body": submission_body,
        "context_note": context_note,
    }


def verify_with_gemini(text: str, input_type: str = "auto") -> Dict[str, Any]:
    """Run Gemini verification with Google Search grounding."""
    if not check_in_scope(text):
        return {
            "status": "out_of_scope",
            "accuracy_score": 0,
            "explanation": OUT_OF_SCOPE_MESSAGE,
            "suggestions": [],
        }

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return {
            "status": "error",
            "accuracy_score": 0,
            "explanation": "Gemini API key not configured. Set GEMINI_API_KEY in .env or Apache/system environment variables.",
            "suggestions": [],
        }

    prepared = _prepare_submission(text, input_type)
    detected_type = prepared["detected_type"]

    prompt = (
        "You are a strict fact-checking and fake-news verification assistant with Google Search grounding.\n\n"
        f"INPUT TYPE: {detected_type}\n"
        f"SUBMISSION:\n{prepared['submission_body']}\n\n"
        "STRICT SCOPE RULE:\n"
        "- Only evaluate news claims, articles, URLs, podcast transcripts/links, and factual statements.\n"
        "- If the submission is a greeting, casual chat, date/time/weather query, joke, coding help, or general non-claim question, reply with EXACTLY:\n"
        '{"status":"out_of_scope","accuracy_score":0,"explanation":"This feature is not available here. Please enter a news claim, article, or link to verify.","suggestions":[]}\n\n'
        "VERIFICATION TASK:\n"
        "1. Use Google Search to cross-reference the core claim(s) against trusted news agencies (Reuters, AP, BBC, etc.), official data (WHO, NASA, CDC, government statistics), and fact-checking archives (Snopes, PolitiFact, FactCheck.org, Reuters Fact Check).\n"
        "2. Apply basic logical reasoning (check dates, source attribution, impossible absolutes, or missing evidence).\n"
        "3. Reply ONLY with a single JSON object (no markdown fences) in this schema:\n"
        '{"status":"ok","accuracy_score":<integer 0-100>,"explanation":"<2-4 concise sentences explaining the reasoning and search evidence>","suggestions":["<credible source or fact-check possibility 1>","<...2>","<...3>"]}\n'
    )

    body_with_search = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "temperature": 0.1,
        },
    }

    last_error = "Gemini API request failed."
    response_json: Dict[str, Any] = {}
    used_live_fallback = False
    fallback_sources: List[str] = []

    for model_name in GEMINI_MODELS:
        endpoint = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        try:
            resp = requests.post(
                endpoint,
                params={"key": api_key},
                json=body_with_search,
                timeout=18,
            )
            if resp.status_code == 200:
                response_json = resp.json()
                break
            err_msg = ""
            try:
                err_msg = resp.json().get("error", {}).get("message", "")
            except Exception:
                err_msg = resp.text[:240]
            last_error = f"Gemini API ({model_name}) returned HTTP {resp.status_code}: {err_msg}"
        except Exception as exc:
            last_error = f"Gemini API ({model_name}) request failed: {exc}"

    # If Google Search Grounding quota/tool is unavailable on this key, ground Gemini using live web/fact-check search results
    if not response_json:
        live = gather_live_evidence(prepared["submission_body"][:600])
        evidence_lines: List[str] = []
        for fc in (live.get("fact_checks") or [])[:4]:
            line = f"- Fact-Check [{fc.get('source', '')}]: {fc.get('title', '')} ({fc.get('link', '')})"
            evidence_lines.append(line)
            if fc.get("link"):
                fallback_sources.append(f"{fc.get('title', '')} [{fc.get('source', '')}] ({fc.get('link', '')})")
        for nm in (live.get("news_matches") or [])[:5]:
            line = f"- News [{nm.get('source', '')}]: {nm.get('title', '')} ({nm.get('link', '')})"
            evidence_lines.append(line)
            if nm.get("reputable") and nm.get("link"):
                fallback_sources.append(f"{nm.get('title', '')} [{nm.get('source', '')}] ({nm.get('link', '')})")
        for wk in (live.get("wikipedia") or [])[:2]:
            evidence_lines.append(f"- Wikipedia [{wk.get('title', '')}]: {wk.get('snippet', '')} ({wk.get('link', '')})")
            if wk.get("link"):
                fallback_sources.append(f"Wikipedia — {wk.get('title', '')} ({wk.get('link', '')})")

        evidence_block = "\n".join(evidence_lines) if evidence_lines else "No matching live news or fact-check items returned."
        grounded_prompt = (
            prompt
            + "\n\nLIVE WEB & FACT-CHECK EVIDENCE:\n"
            + evidence_block
            + "\nBase your accuracy_score, explanation, and suggestions on this live evidence and sound logical reasoning."
        )
        body_no_tool = {
            "contents": [{"parts": [{"text": grounded_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        for model_name in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"):
            endpoint = f"{GEMINI_API_BASE}/{model_name}:generateContent"
            try:
                resp = requests.post(
                    endpoint,
                    params={"key": api_key},
                    json=body_no_tool,
                    timeout=18,
                )
                if resp.status_code == 200:
                    response_json = resp.json()
                    used_live_fallback = True
                    break
            except Exception as exc:
                last_error = f"Gemini API ({model_name}) request failed: {exc}"

    if not response_json:
        return {
            "status": "error",
            "accuracy_score": 0,
            "explanation": last_error,
            "suggestions": [],
        }

    raw_text = _extract_response_text(response_json)
    sources = extract_grounding_sources(response_json) or fallback_sources
    decoded = _parse_json_payload(raw_text)

    if not decoded or "status" not in decoded:
        preview = raw_text[:500] if raw_text else "Empty response from Gemini API."
        return {
            "status": "error",
            "accuracy_score": 0,
            "explanation": f"Unexpected Gemini response format: {preview}",
            "suggestions": sources,
        }

    status = str(decoded.get("status", "ok")).strip().lower()
    if status == "out_of_scope":
        return {
            "status": "out_of_scope",
            "accuracy_score": 0,
            "explanation": OUT_OF_SCOPE_MESSAGE,
            "suggestions": [],
            "input_type": detected_type,
            "engine": "gemini_search_grounding",
        }

    try:
        raw_score = int(round(float(decoded.get("accuracy_score", 50))))
    except (TypeError, ValueError):
        raw_score = 50
    score = max(0, min(100, raw_score))

    explanation = str(decoded.get("explanation", "") or "").strip()
    if prepared["context_note"] and prepared["context_note"] not in explanation:
        explanation = f"{prepared['context_note']}. {explanation}".strip()

    suggestions_raw = decoded.get("suggestions") or []
    if not isinstance(suggestions_raw, list):
        suggestions_raw = [str(suggestions_raw)]

    suggestions: List[str] = []
    for item in [str(x).strip() for x in suggestions_raw if str(x).strip()] + sources:
        if item not in suggestions:
            suggestions.append(item)

    return {
        "status": "ok",
        "input_type": detected_type,
        "engine": "gemini_live_grounded" if used_live_fallback else "gemini_search_grounding",
        "accuracy_score": score,
        "explanation": explanation or "Verification completed using Gemini AI and live search evidence.",
        "suggestions": suggestions[:6],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini API Fake News Verification Engine")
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

    result = verify_with_gemini(raw_input, args.type)
    if "input_type" not in result:
        result["input_type"] = detect_input_type(raw_input, args.type)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
