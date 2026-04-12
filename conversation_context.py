"""Lightweight in-memory conversation context for follow-up resolution."""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ChatConversationContext:
    last_models: List[str] = field(default_factory=list)
    last_primary_model: Optional[str] = None
    last_compare_candidates: List[str] = field(default_factory=list)
    last_budget: Optional[str] = None
    last_usage: Optional[str] = None
    last_question: Optional[str] = None
    updated_at: float = 0.0


class ConversationContextStore:
    def __init__(self, max_items: int = 500):
        self._store: Dict[int, ChatConversationContext] = {}
        self.max_items = max_items

    def get(self, chat_id: Optional[int]) -> Optional[ChatConversationContext]:
        if chat_id is None:
            return None
        return self._store.get(chat_id)

    def clear(self, chat_id: Optional[int]):
        if chat_id is None:
            return
        self._store.pop(chat_id, None)

    def update(self, chat_id: Optional[int], payload: Optional[Dict]):
        if chat_id is None or not payload:
            return

        context = self._store.get(chat_id) or ChatConversationContext()

        if "last_models" in payload:
            models = payload.get("last_models") or []
            context.last_models = models[:3]

        if "last_primary_model" in payload:
            context.last_primary_model = payload.get("last_primary_model")

        if "last_compare_candidates" in payload:
            context.last_compare_candidates = (payload.get("last_compare_candidates") or [])[:3]

        budget = payload.get("last_budget")
        if budget:
            context.last_budget = budget

        usage = payload.get("last_usage")
        if usage:
            context.last_usage = usage

        question = payload.get("last_question")
        if question:
            context.last_question = question

        context.updated_at = time.time()
        self._store[chat_id] = context

        logging.debug(
            "CTX: stored chat_id=%s last_primary_model=%s last_models=%s compare_candidates=%s",
            chat_id,
            context.last_primary_model,
            context.last_models,
            context.last_compare_candidates,
        )

        self._evict_if_needed()

    def _evict_if_needed(self):
        if len(self._store) <= self.max_items:
            return

        sorted_items = sorted(self._store.items(), key=lambda item: item[1].updated_at)
        overflow = len(self._store) - self.max_items
        for chat_id, _ in sorted_items[:overflow]:
            self._store.pop(chat_id, None)
