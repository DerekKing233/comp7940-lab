"""Lightweight checks for follow-up context resolution."""

from conversation_context import ConversationContextStore
from recommendation_service import build_recommendation_request


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def retrieve_relevant_cars(self, user_query: str, top_k: int = 6):
        self.queries.append(user_query)
        lowered = (user_query or "").lower()
        model = "Generic EV"

        if "bmw" in lowered or "3 series" in lowered:
            model = "BMW 3 Series"
        elif "model y" in lowered:
            model = "Model Y"
        elif "seal" in lowered:
            model = "Seal"
        elif "model 3" in lowered:
            model = "Model 3"

        return [
            {
                "document": f"Mock chunk for: {user_query}",
                "cmetadata": {"model": model},
                "display_name": model,
                "distance": 0.1,
            }
        ]


def _update_chat(store: ConversationContextStore, chat_id: int, route: dict):
    store.update(chat_id, route.get("context_update"))


def main():
    retriever = FakeRetriever()
    store = ConversationContextStore()

    # Case 1: Hard regression - single model context must be inherited.
    route_1a = build_recommendation_request("how about bmw3 series", retriever, chat_context=store.get(1))
    assert route_1a["llm_needed"] is True
    _update_chat(store, 1, route_1a)
    context_1 = store.get(1)
    assert context_1 is not None
    assert context_1.last_primary_model == "BMW 3 Series"

    route_1b = build_recommendation_request("is it worth buying?", retriever, chat_context=store.get(1))
    assert route_1b["request_type"] == "rag_query"
    assert route_1b["llm_needed"] is True
    assert "For BMW 3 Series" in route_1b["resolved_query"]
    assert retriever.queries[-1] == route_1b["resolved_query"]
    assert "BMW 3 Series" in route_1b["prompt"]
    assert "Do not switch to unrelated generic recommendation lists" in route_1b["prompt"]

    # Case 2: Single model context for Model Y maintenance follow-up.
    route_2a = build_recommendation_request("tell me about model y", retriever, chat_context=store.get(2))
    assert route_2a["llm_needed"] is True
    _update_chat(store, 2, route_2a)
    context_2 = store.get(2)
    assert context_2 is not None
    assert context_2.last_primary_model == "Model Y"

    route_2b = build_recommendation_request("what about maintenance?", retriever, chat_context=store.get(2))
    assert route_2b["request_type"] == "rag_query"
    assert route_2b["llm_needed"] is True
    assert "For Model Y" in route_2b["resolved_query"]
    assert retriever.queries[-1] == route_2b["resolved_query"]
    assert "Model Y" in route_2b["prompt"]

    # Case 3: Compare context should be inherited.
    route_3a = build_recommendation_request("compare seal and model 3", retriever, chat_context=store.get(3))
    assert route_3a["llm_needed"] is True
    _update_chat(store, 3, route_3a)

    route_3b = build_recommendation_request(
        "which one is better for commuting?",
        retriever,
        chat_context=store.get(3),
    )
    assert route_3b["request_type"] == "rag_query"
    assert route_3b["llm_needed"] is True
    assert "Between Seal, Model 3" in route_3b["resolved_query"]
    assert retriever.queries[-1] == route_3b["resolved_query"]

    # Case 4: Fresh chat with no context should ask for clarification.
    route_4 = build_recommendation_request("is it worth buying?", retriever, chat_context=None)
    assert route_4["request_type"] == "rag_query"
    assert route_4["llm_needed"] is False
    assert "mention the car model" in route_4["reply_text"].lower()

    print("Follow-up context checks passed.")


if __name__ == "__main__":
    main()
