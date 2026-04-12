"""Service layer for request routing and recommendation orchestration."""

import logging
import re
from typing import Dict, List, Optional

from conversation_context import ChatConversationContext
from prompts import (
    build_greeting_message,
    build_out_of_scope_message,
    build_rag_prompt,
    detect_compare_style,
    detect_request_type,
)
from retriever import CarRetriever, extract_car_names


FOLLOW_UP_PATTERNS = (
    re.compile(r"^is it worth buying\??$", re.IGNORECASE),
    re.compile(r"^what about the price\??$", re.IGNORECASE),
    re.compile(r"^how about maintenance\??$", re.IGNORECASE),
    re.compile(r"^which one is better.*$", re.IGNORECASE),
    re.compile(r"^is it good for family use\??$", re.IGNORECASE),
    re.compile(r"^what about range\??$", re.IGNORECASE),
    re.compile(r"^what about charging\??$", re.IGNORECASE),
    re.compile(r"^what about fuel economy\??$", re.IGNORECASE),
    re.compile(r"^what about reliability\??$", re.IGNORECASE),
    re.compile(r"^what about resale value\??$", re.IGNORECASE),
    re.compile(r"^should i buy it\??$", re.IGNORECASE),
    re.compile(r"^is it a good choice\??$", re.IGNORECASE),
    re.compile(r"^any thoughts\??$", re.IGNORECASE),
    re.compile(r"^is it good\??$", re.IGNORECASE),
)

PRONOUN_FOLLOW_UP_HINTS = (
    "it",
    "that",
    "this",
    "which one",
    "what about",
    "how about",
)

MODEL_MENTION_PATTERNS = (
    re.compile(r"\bmodel\s*[a-z0-9]+\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*series\b", re.IGNORECASE),
    re.compile(r"\b[a-z]{2,12}\s*\d+\s*series\b", re.IGNORECASE),
    re.compile(r"\batto\s*\d+\b", re.IGNORECASE),
)

BRAND_HINTS = (
    "bmw",
    "tesla",
    "byd",
    "toyota",
    "honda",
    "mercedes",
    "audi",
    "volkswagen",
    "xpeng",
    "nio",
    "li auto",
    "zeekr",
)

MODEL_KEYWORDS = (
    "model y",
    "model 3",
    "seal",
    "atto 3",
    "3 series",
    "5 series",
    "civic",
    "accord",
    "corolla",
)

GENERIC_MODEL_PHRASES = (
    "how about",
    "tell me about",
    "what about",
    "any thoughts on",
    "thoughts on",
    "recommend",
    "suggest",
    "budget",
    "commuting",
    "daily use",
    "family",
    "price",
    "range",
    "maintenance",
    "reliability",
    "resale value",
    "worth buying",
    "which one",
    "better",
)

CONTEXT_LEAD_PATTERN = re.compile(
    r"^(how about|tell me about|what about|any thoughts on|thoughts on|is|how's|hows|for|regarding)\s+",
    re.IGNORECASE,
)

BRAND_DISPLAY_MAP = {
    "bmw": "BMW",
    "byd": "BYD",
    "nio": "NIO",
    "xpeng": "XPeng",
    "tesla": "Tesla",
    "toyota": "Toyota",
    "honda": "Honda",
    "mercedes": "Mercedes",
    "audi": "Audi",
    "volkswagen": "Volkswagen",
    "zeekr": "Zeekr",
    "wuling": "Wuling",
    "geely": "Geely",
    "nissan": "Nissan",
    "ford": "Ford",
    "chevrolet": "Chevrolet",
}

BUDGET_PATTERNS = (
    re.compile(r"\b(?:rmb|hkd|usd)\s?\d+[kKmM]?\b", re.IGNORECASE),
    re.compile(r"\b\d+[kKmM]\b"),
)

USAGE_HINTS = {
    "commuting": "commuting",
    "commute": "commuting",
    "daily use": "daily use",
    "family": "family use",
    "hong kong": "Hong Kong roads",
    "long trip": "long trip",
    "charging": "charging",
    "maintenance": "maintenance",
}


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def _is_ambiguous_followup(user_message: str) -> bool:
    lowered = _normalize(user_message)

    if any(pattern.match(lowered) for pattern in FOLLOW_UP_PATTERNS):
        return True

    words = lowered.split()
    is_short = len(words) <= 12
    has_pronoun_hint = any(hint in lowered for hint in PRONOUN_FOLLOW_UP_HINTS)
    has_question = (
        "?" in lowered
        or lowered.startswith("what")
        or lowered.startswith("which")
        or lowered.startswith("is it")
        or lowered.startswith("should i")
    )

    return is_short and has_pronoun_hint and has_question


def _has_explicit_car_reference(user_message: str, extracted_names: List[str]) -> bool:
    lowered = _normalize(user_message)

    if extracted_names:
        return True

    if any(pattern.search(lowered) for pattern in MODEL_MENTION_PATTERNS):
        return True

    if any(brand in lowered for brand in BRAND_HINTS):
        return True

    if any(keyword in lowered for keyword in MODEL_KEYWORDS):
        return True

    return False


def _canonicalize_brand_token(token: str) -> str:
    if not token:
        return token
    lowered = token.lower()
    return BRAND_DISPLAY_MAP.get(lowered, token)


def _clean_model_candidate(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    cleaned = cleaned.strip(" ,\uff0c\u3001/.?!")
    cleaned = CONTEXT_LEAD_PATTERN.sub("", cleaned)

    cleaned = re.sub(
        r"\b([a-z]{2,12})\s*(\d)\s*series\b",
        lambda m: f"{_canonicalize_brand_token(m.group(1))} {m.group(2)} Series",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\bmodel\s*([a-z0-9]+)\b",
        lambda m: f"Model {m.group(1).upper()}",
        cleaned,
        flags=re.IGNORECASE,
    )

    pieces = []
    for token in cleaned.split():
        token = _canonicalize_brand_token(token)
        pieces.append(token)
    cleaned = " ".join(pieces).strip()

    if cleaned and cleaned.islower():
        cleaned = cleaned.title()

    return cleaned


def _is_useful_model_name(candidate: str) -> bool:
    text = (candidate or "").strip()
    if not text:
        return False

    lowered = text.lower()
    if len(text) < 2 or len(text) > 60:
        return False

    if any(phrase in lowered for phrase in GENERIC_MODEL_PHRASES):
        return False

    if not re.search(r"[a-zA-Z0-9\u4e00-\u9fff]", text):
        return False

    # Keep short model labels and known brand/model forms.
    if any(brand in lowered for brand in BRAND_HINTS):
        return True
    if any(keyword in lowered for keyword in MODEL_KEYWORDS):
        return True
    if any(pattern.search(lowered) for pattern in MODEL_MENTION_PATTERNS):
        return True
    if re.search(r"\d", text):
        return True

    tokens = text.split()
    return 1 <= len(tokens) <= 3


def _normalize_model_names(names: List[str]) -> List[str]:
    normalized: List[str] = []
    seen = set()

    for name in names:
        cleaned = _clean_model_candidate(name)
        if not _is_useful_model_name(cleaned):
            continue

        key = cleaned.casefold()
        if key in seen:
            continue

        seen.add(key)
        normalized.append(cleaned)

    return normalized[:3]


def _extract_budget(text: str) -> Optional[str]:
    for pattern in BUDGET_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def _extract_usage(text: str) -> Optional[str]:
    lowered = _normalize(text)
    found = []
    for key, value in USAGE_HINTS.items():
        if key in lowered and value not in found:
            found.append(value)

    if not found:
        return None

    return ", ".join(found[:3])


def _extract_model_mentions(text: str, records: List[Dict], candidate_names: List[str]) -> List[str]:
    mentions: List[str] = []
    seen = set()

    def add(name: str):
        cleaned = _clean_model_candidate(name)
        if not _is_useful_model_name(cleaned):
            return

        key = cleaned.casefold()
        if key in seen:
            return

        seen.add(key)
        mentions.append(cleaned)

    for name in candidate_names:
        add(name)

    lowered = _normalize(text)

    for pattern in MODEL_MENTION_PATTERNS:
        for match in pattern.findall(text):
            add(match)

    for keyword in MODEL_KEYWORDS:
        if keyword in lowered:
            add(keyword.title())

    for row in records[:3]:
        display_name = row.get("display_name")
        if display_name:
            add(str(display_name))

    return mentions[:3]


def _extract_primary_model(
    resolved_message: str,
    candidate_names: List[str],
    records: List[Dict],
    compare_style: bool,
) -> Optional[str]:
    if compare_style:
        return None

    normalized_candidates = _normalize_model_names(candidate_names)
    if len(normalized_candidates) == 1:
        return normalized_candidates[0]
    if len(normalized_candidates) >= 2:
        return None

    for pattern in MODEL_MENTION_PATTERNS:
        for match in pattern.findall(resolved_message):
            cleaned = _clean_model_candidate(match)
            if _is_useful_model_name(cleaned):
                return cleaned

    for row in records[:3]:
        display_name = _clean_model_candidate(str(row.get("display_name") or ""))
        if _is_useful_model_name(display_name):
            return display_name

    return None


def _resolve_followup_message(
    user_message: str,
    chat_context: Optional[ChatConversationContext],
) -> tuple[str, bool, Optional[str], List[str]]:
    candidate_names = _normalize_model_names(extract_car_names(user_message))

    if _has_explicit_car_reference(user_message, candidate_names):
        return user_message, False, None, candidate_names

    if not _is_ambiguous_followup(user_message):
        return user_message, False, None, candidate_names

    if not chat_context:
        return (
            user_message,
            False,
            "Could you mention the car model or shortlist you mean? I can then give a precise answer.",
            candidate_names,
        )

    compare_candidates = _normalize_model_names(chat_context.last_compare_candidates)
    if len(compare_candidates) >= 2:
        cars = ", ".join(compare_candidates[:3])
        return (
            f"Between {cars}, {user_message}",
            True,
            None,
            compare_candidates[:3],
        )

    primary_model = _clean_model_candidate(chat_context.last_primary_model or "")
    if not _is_useful_model_name(primary_model):
        model_memory = _normalize_model_names(chat_context.last_models)
        if len(model_memory) == 1:
            primary_model = model_memory[0]
        elif model_memory:
            primary_model = model_memory[0]

    if _is_useful_model_name(primary_model):
        return (
            f"For {primary_model}, {user_message}",
            True,
            None,
            [primary_model],
        )

    if chat_context.last_budget or chat_context.last_usage:
        hints = []
        if chat_context.last_budget:
            hints.append(f"budget {chat_context.last_budget}")
        if chat_context.last_usage:
            hints.append(f"usage {chat_context.last_usage}")
        prefix = ", ".join(hints)
        return f"Given {prefix}, {user_message}", True, None, candidate_names

    return (
        user_message,
        False,
        "Could you mention the car model or shortlist you mean? I can then give a precise answer.",
        candidate_names,
    )


def _build_context_update(
    original_message: str,
    resolved_message: str,
    compare_style: bool,
    candidate_names: List[str],
    records: List[Dict],
) -> Dict:
    normalized_candidates = _normalize_model_names(candidate_names)
    models = _extract_model_mentions(resolved_message, records, normalized_candidates)
    primary_model = _extract_primary_model(
        resolved_message=resolved_message,
        candidate_names=normalized_candidates,
        records=records,
        compare_style=compare_style,
    )

    if primary_model:
        models = [primary_model] + [name for name in models if name.casefold() != primary_model.casefold()]
        models = models[:3]

    compare_candidates: List[str] = []
    if compare_style:
        compare_candidates = _normalize_model_names(normalized_candidates or models)
        if len(compare_candidates) < 2:
            compare_candidates = _normalize_model_names(models)
        compare_candidates = compare_candidates[:3]

    budget = _extract_budget(resolved_message)
    usage = _extract_usage(resolved_message)

    return {
        "last_models": models,
        "last_primary_model": primary_model,
        "last_compare_candidates": compare_candidates,
        "last_budget": budget,
        "last_usage": usage,
        "last_question": original_message,
    }


def build_recommendation_request(
    user_message: str,
    retriever: CarRetriever,
    chat_context: Optional[ChatConversationContext] = None,
) -> Dict:
    request_type = detect_request_type(user_message)

    if request_type == "greeting":
        return {
            "request_type": "greeting",
            "llm_needed": False,
            "reply_text": build_greeting_message(),
        }

    if request_type == "out_of_scope":
        return {
            "request_type": "out_of_scope",
            "llm_needed": False,
            "reply_text": build_out_of_scope_message(),
        }

    # Unified RAG flow for all car-related questions (recommendation, comparison, factual).
    resolved_query, used_context, clarification, initial_names = _resolve_followup_message(
        user_message, chat_context
    )

    logging.info("RAG: raw_user_message=%s", user_message)
    logging.info("RAG: resolved_query=%s", resolved_query)

    # If ambiguous follow-up has no reliable context, ask one short clarification.
    if clarification:
        return {
            "request_type": "rag_query",
            "llm_needed": False,
            "reply_text": clarification,
            "used_context": used_context,
            "resolved_query": resolved_query,
            "resolved_message": resolved_query,
        }

    candidate_names = _normalize_model_names(extract_car_names(resolved_query))
    if not candidate_names:
        candidate_names = _normalize_model_names(initial_names)

    compare_style = detect_compare_style(resolved_query, candidate_names)
    records = retriever.retrieve_relevant_cars(resolved_query, top_k=6)

    prompt = build_rag_prompt(
        user_message=resolved_query,
        records=records,
        compare_style=compare_style,
        candidate_names=candidate_names,
    )

    context_update = _build_context_update(
        original_message=user_message,
        resolved_message=resolved_query,
        compare_style=compare_style,
        candidate_names=candidate_names,
        records=records,
    )

    return {
        "request_type": "rag_query",
        "llm_needed": True,
        "prompt": prompt,
        "retrieved_count": len(records),
        "compare_style": compare_style,
        "used_context": used_context,
        "resolved_query": resolved_query,
        "resolved_message": resolved_query,
        "context_update": context_update,
    }
