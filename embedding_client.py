import logging
import os
from typing import List, Optional
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


class HuggingFaceEmbeddingClient:
    """Thin client for HF embedding inference over HTTP."""

    def __init__(self):
        self.token = os.getenv("HF_TOKEN")
        self.model_id = os.getenv("HF_EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")
        self.api_url = os.getenv("HF_EMBED_API_URL")

    def is_ready(self) -> bool:
        return bool(self.token and self.model_id and self.api_url)

    def embed_query(self, text: str) -> Optional[List[float]]:
        if not self.is_ready():
            logging.warning("HF EMBED: missing HF_TOKEN / HF_EMBED_MODEL / HF_EMBED_API_URL.")
            return None

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        payload_candidates = [
            {"model": self.model_id, "inputs": [text]},
            {"model": self.model_id, "input": [text]},
            {"inputs": [text]},
        ]

        for payload in payload_candidates:
            try:
                response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
                if response.status_code >= 400:
                    continue

                embedding = self._parse_embedding_response(response.json())
                if embedding:
                    return embedding
            except Exception:
                logging.exception("HF EMBED: embedding request failed.")
                return None

        logging.error("HF EMBED: unable to parse embedding response from endpoint.")
        return None

    @staticmethod
    def _parse_embedding_response(body) -> Optional[List[float]]:
        # Common OpenAI-style: {"data":[{"embedding":[...]}]}
        if isinstance(body, dict):
            data = body.get("data")
            if isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict) and isinstance(first.get("embedding"), list):
                    return first["embedding"]

            embeddings = body.get("embeddings")
            if isinstance(embeddings, list) and embeddings:
                first = embeddings[0]
                if isinstance(first, list):
                    return first

            if isinstance(body.get("embedding"), list):
                return body["embedding"]

        # Some HF endpoints return [[...]]
        if isinstance(body, list) and body:
            if isinstance(body[0], list):
                return body[0]
            if isinstance(body[0], (int, float)):
                return body

        return None


_default_client = HuggingFaceEmbeddingClient()


def embed_query(text: str) -> Optional[List[float]]:
    return _default_client.embed_query(text)