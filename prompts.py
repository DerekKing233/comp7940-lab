"""Prompt and message helpers for the Telegram car recommendation bot."""

import re
from typing import Dict, List, Optional


_GREETING_TERMS = {
    "hello",
    "hi",
    "hey",
    "good morning",
    "good evening",
    "thanks",
    "thank you",
    "thx",
    "你好",
    "您好",
    "在吗",
    "谢谢",
}

# Clearly unrelated requests (only these should map to out_of_scope).
_OUT_OF_SCOPE_HINTS = (
    "weather",
    "temperature",
    "rain",
    "translate",
    "translation",
    "math",
    "equation",
    "history",
    "stock",
    "exchange rate",
    "coding question",
    "python bug",
    "what's the weather",
    "what is the weather",
    "translate this",
    "solve this math",
    "今天天气",
    "明天天气",
    "翻译",
    "数学",
)

# Broad car-related signals.
_CAR_FEATURE_HINTS = (
    "car",
    "cars",
    "vehicle",
    "automotive",
    "ev",
    "electric",
    "hybrid",
    "suv",
    "sedan",
    "hatchback",
    "range",
    "price",
    "fuel economy",
    "battery",
    "family car",
    "commuting",
    "commute",
    "daily use",
    "recommend",
    "recommendation",
    "suggestion",
    "compare",
    "worth buying",
    "suitable",
    "汽车",
    "车型",
    "电车",
    "通勤",
    "预算",
    "推荐",
    "比较",
)

_CAR_BRANDS = (
    "bmw",
    "tesla",
    "byd",
    "toyota",
    "honda",
    "mercedes",
    "benz",
    "audi",
    "volkswagen",
    "xpeng",
    "nio",
    "li auto",
    "zeekr",
    "wuling",
    "geely",
    "nissan",
    "ford",
    "chevrolet",
)

_MODEL_KEYWORDS = (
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

_MODEL_PATTERNS = (
    re.compile(r"\bmodel\s*[a-z0-9]+\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*series\b", re.IGNORECASE),
    re.compile(r"\batto\s*\d+\b", re.IGNORECASE),
)

_COMPARE_PATTERNS = (
    re.compile(r"\bcompare\b", re.IGNORECASE),
    re.compile(r"\bvs\b", re.IGNORECASE),
    re.compile(r"\bversus\b", re.IGNORECASE),
)

_COMPARE_PHRASES = (
    "which one is better",
    "which one is more suitable",
    "which is better",
    "which is more suitable",
    "比较",
    "对比",
    "哪个更好",
    "哪个更适合",
)


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def _contains_any(lowered_text: str, terms: tuple) -> bool:
    return any(term in lowered_text for term in terms)


def _has_model_pattern(lowered_text: str) -> bool:
    return any(pattern.search(lowered_text) for pattern in _MODEL_PATTERNS)


def is_car_related(user_message: str) -> bool:
    lowered = _normalize(user_message)

    if _contains_any(lowered, _CAR_FEATURE_HINTS):
        return True
    if _contains_any(lowered, _CAR_BRANDS):
        return True
    if _contains_any(lowered, _MODEL_KEYWORDS):
        return True
    if _has_model_pattern(lowered):
        return True

    return False


def _is_clear_out_of_scope(lowered_text: str) -> bool:
    """Only classify as out_of_scope when explicitly unrelated and not car-related."""
    has_out_hint = _contains_any(lowered_text, _OUT_OF_SCOPE_HINTS)
    if not has_out_hint:
        return False

    # Protect car-related requests from false out_of_scope classification.
    return not is_car_related(lowered_text)


def detect_request_type(user_message: str) -> str:
    """Top-level categories: greeting / out_of_scope / rag_query."""
    lowered = _normalize(user_message)

    if not lowered:
        return "greeting"

    if lowered in _GREETING_TERMS:
        return "greeting"

    if _is_clear_out_of_scope(lowered):
        return "out_of_scope"

    # Default for any car-related or potentially car-related message.
    return "rag_query"


def detect_compare_style(user_message: str, extracted_names: Optional[List[str]] = None) -> bool:
    """Soft signal only. Does not control routing."""
    lowered = _normalize(user_message)

    if any(phrase in lowered for phrase in _COMPARE_PHRASES):
        return True

    if any(pattern.search(lowered) for pattern in _COMPARE_PATTERNS):
        return True

    if extracted_names and 2 <= len(extracted_names) <= 3:
        return True

    return False


def build_start_message() -> str:
    return (
        "Hi! I'm a car recommendation bot. I can help you find suitable cars by budget, "
        "usage, and preferences, or compare multiple models for you."
    )


def build_help_message() -> str:
    return (
        "You can ask me things like:\n"
        "- Recommend EVs around RMB 200k for daily commuting\n"
        "- My budget is RMB 150k, I want an SUV. Any suggestions?\n"
        "- Compare Tesla Model 3, BYD Seal, and XPeng P7"
    )


def build_greeting_message() -> str:
    return (
        "Hi! I can recommend cars based on budget, usage, and preferences, "
        "or compare multiple models using the knowledge base."
    )


def build_out_of_scope_message() -> str:
    return (
        "This assistant is focused on cars. Please ask a car-related question, "
        "for example recommendations, comparisons, range, or pricing."
    )


def _format_record(record: Dict) -> str:
    doc = str(record.get("document") or "").strip()
    metadata = record.get("cmetadata")
    distance = record.get("distance")

    chunks = []
    if doc:
        chunks.append(f"document: {doc[:280]}")

    if isinstance(metadata, dict) and metadata:
        preview = []
        for key, value in metadata.items():
            if value is None:
                continue
            preview.append(f"{key}={value}")
            if len(preview) >= 8:
                break
        if preview:
            chunks.append("metadata: " + "; ".join(preview))

    if distance is not None:
        chunks.append(f"distance: {distance}")

    return " | ".join(chunks) if chunks else "(empty record)"


def _build_context(records: List[Dict], max_items: int = 6) -> str:
    if not records:
        return "(No strongly matching chunks were retrieved from the knowledge base.)"

    lines = []
    for i, row in enumerate(records[:max_items], start=1):
        lines.append(f"{i}. {_format_record(row)}")
    return "\n".join(lines)


def build_rag_prompt(
    user_message: str,
    records: List[Dict],
    compare_style: bool = False,
    candidate_names: Optional[List[str]] = None,
) -> str:
    context = _build_context(records, max_items=6)
    names_line = ", ".join(candidate_names or [])
    focus_instruction = ""

    if not compare_style and candidate_names and len(candidate_names) == 1:
        focus_instruction = f"""
Focus requirement:
- The user is asking about a specific model: {candidate_names[0]}.
- Keep your answer centered on this model.
- Do not switch to unrelated generic recommendation lists unless the user explicitly asks for alternatives.
""".strip()
    elif compare_style and candidate_names and len(candidate_names) >= 2:
        focus_instruction = f"""
Focus requirement:
- Keep the comparison centered on these cars: {", ".join(candidate_names[:3])}.
- Do not replace them with unrelated models.
""".strip()

    if compare_style:
        style_instruction = """
Style target (comparison):
- Keep the answer structured but concise.
- Focus on practical differences and trade-offs.
- Prefer short sections and avoid database-dump wording.
Suggested structure:
1. Cars Compared
2. Key Dimensions
3. Pros and Cons by Car
4. Best Fit User Profile
5. Final Recommendation
""".strip()
    else:
        style_instruction = """
Style target (recommendation/chat):
- Keep the answer concise and conversational.
- Avoid long reports.
- If the user request is vague, either ask ONE short clarifying question OR make light assumptions and give 2-3 options.
Suggested structure:
1. Quick Understanding
2. 2-3 Practical Options
3. One-line Reason per Option
4. Suggested Next Step
""".strip()

    return f"""
You are a helpful car chatbot.
Respond in ENGLISH ONLY.
Keep responses concise and Telegram-friendly.

Grounding requirements:
- Use the retrieved knowledge chunks below as the PRIMARY source.
- Do NOT invent unsupported facts.
- If knowledge is limited or weak, briefly state that and still provide a helpful answer and next step.
- For weak or partial matches, do not hard-reject; answer naturally with the closest relevant context.

User question:
{user_message}

Possible car names extracted (soft signal only):
{names_line if names_line else '(none)'}

Retrieved knowledge chunks:
{context}

{focus_instruction}

{style_instruction}
""".strip()
