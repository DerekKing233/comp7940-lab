"""Lightweight routing checks for top-level request classification."""

from prompts import detect_request_type


def main():
    cases = [
        ("How about BMW 3 series?", "rag_query"),
        ("Tell me about Model Y", "rag_query"),
        ("Is BYD Seal good?", "rag_query"),
        ("What is the range of Model Y?", "rag_query"),
        ("Recommend me a car", "rag_query"),
        ("Compare Seal and Model 3", "rag_query"),
        ("Recommend EVs around RMB 200k for daily commuting", "rag_query"),
        ("What's the weather today?", "out_of_scope"),
        ("Translate this paragraph", "out_of_scope"),
        ("Solve this math problem", "out_of_scope"),
    ]

    for text, expected in cases:
        actual = detect_request_type(text)
        assert actual == expected, f"Expected {expected}, got {actual} for input: {text}"

    print("Routing checks passed.")


if __name__ == "__main__":
    main()