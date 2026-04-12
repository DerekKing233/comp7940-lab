import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

from embedding_client import embed_query
from pg_client import PostgresClient

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def _split_env_list(name: str, default_values: List[str]) -> List[str]:
    raw = os.getenv(name, "")
    if not raw.strip():
        return default_values
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class RetrievalConfig:
    # Table / column assumptions for teammate-friendly adjustment.
    table_schema: str = os.getenv("PG_KB_SCHEMA", "public")
    table_name: str = os.getenv("PG_KB_TABLE", "langchain_pg_embedding")
    vector_column: str = os.getenv("PG_KB_VECTOR_COLUMN", "embedding")
    document_column: str = os.getenv("PG_KB_DOCUMENT_COLUMN", "document")
    metadata_column: str = os.getenv("PG_KB_METADATA_COLUMN", "cmetadata")

    # Placeholder metadata keys. Update after inspecting real rows.
    metadata_name_keys: List[str] = field(
        default_factory=lambda: _split_env_list("METADATA_NAME_KEYS", ["car_name", "name", "model", "title"])
    )
    metadata_brand_keys: List[str] = field(
        default_factory=lambda: _split_env_list("METADATA_BRAND_KEYS", ["brand", "make"])
    )
    metadata_price_keys: List[str] = field(
        default_factory=lambda: _split_env_list("METADATA_PRICE_KEYS", ["price", "price_range"])
    )
    metadata_fuel_keys: List[str] = field(
        default_factory=lambda: _split_env_list("METADATA_FUEL_KEYS", ["fuel_type", "energy_type"])
    )
    metadata_range_keys: List[str] = field(
        default_factory=lambda: _split_env_list("METADATA_RANGE_KEYS", ["range", "range_km"])
    )


COMPARE_SEPARATORS_PATTERN = re.compile(
    r"\s*(?:\u3001|\uff0c|,|/|\band\b|\bvs\b|\bVS\b|\bversus\b|\u548c|\u4e0e|\u8ddf)\s*",
    re.IGNORECASE,
)
COMPARE_LEAD_PATTERN = re.compile(r"^(\u5e2e\u6211)?(\u6bd4\u8f83|\u5bf9\u6bd4|compare)\s*", re.IGNORECASE)
COMPARE_TAIL_PATTERN = re.compile(
    r"(\u54ea\u4e2a\u597d|\u54ea\u4e2a|\u54ea\u6b3e|\u8c01\u66f4|\u66f4\u9002\u5408|\u66f4\u63a8\u8350|which one is better|which one is more suitable).*$",
    re.IGNORECASE,
)

LIKELY_NAME_BLOCKLIST = (
    "budget",
    "recommend",
    "recommendation",
    "suggestion",
    "suggestions",
    "suitable",
    "commute",
    "commuting",
    "daily",
    "weather",
    "temperature",
    "rain",
    "which",
    "better",
    "more suitable",
    "i want",
    "my ",
    "any ",
    "help me",
    "for ",
    "price",
    "rmb",
    "预算",
    "推荐",
    "通勤",
    "适合",
    "天气",
)

LIKELY_NAME_HINTS = (
    "tesla",
    "byd",
    "xpeng",
    "model",
    "bmw",
    "audi",
    "toyota",
    "honda",
    "nissan",
    "mercedes",
    "benz",
    "volkswagen",
    "ford",
    "chevrolet",
    "hyundai",
    "kia",
    "wuling",
    "geely",
    "nio",
    "li auto",
    "比亚迪",
    "特斯拉",
    "小鹏",
    "本田",
    "丰田",
    "大众",
)


def normalize_candidate_name(name: str) -> str:
    name = re.sub(r"\s+", " ", (name or "").strip())
    return name.strip(" ,\uff0c\u3001/")


def _is_likely_car_name(candidate: str) -> bool:
    if not candidate:
        return False

    text = candidate.strip()
    lowered = text.lower()

    if len(text) < 2 or len(text) > 60:
        return False

    if any(ch in text for ch in ["?", "!", ":", ";"]):
        return False

    if any(token in lowered for token in LIKELY_NAME_BLOCKLIST):
        return False

    token_count = len(text.split())
    if token_count > 6:
        return False

    # CJK candidate (e.g., 比亚迪海豚、本田飞度)
    if re.search(r"[\u4e00-\u9fff]", text):
        return len(text.replace(" ", "")) <= 18

    # English-like candidate heuristics.
    if re.search(r"\d", text):
        return True

    if any(hint in lowered for hint in LIKELY_NAME_HINTS):
        return True

    # Accept short alphanumeric labels as a fallback (e.g., Civic, Corolla, Polo).
    tokens = text.split()
    if 1 <= len(tokens) <= 3 and all(re.fullmatch(r"[A-Za-z0-9-]+", tok) for tok in tokens):
        return True

    return False


def extract_car_names(user_text: str) -> List[str]:
    text = (user_text or "").strip()
    text = COMPARE_LEAD_PATTERN.sub("", text)
    text = COMPARE_TAIL_PATTERN.sub("", text)

    parts = COMPARE_SEPARATORS_PATTERN.split(text)
    names = []
    seen = set()

    for part in parts:
        candidate = normalize_candidate_name(part)
        if not _is_likely_car_name(candidate):
            continue

        key = candidate.casefold()
        if key in seen:
            continue

        seen.add(key)
        names.append(candidate)

    return names


class CarRetriever:
    def __init__(self, pg_client: Optional[PostgresClient] = None, config: Optional[RetrievalConfig] = None):
        self.pg = pg_client or PostgresClient()
        self.config = config or RetrievalConfig()

    @staticmethod
    def _to_vector_literal(vector: List[float]) -> str:
        return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"

    def retrieve_relevant_cars(self, user_query: str, top_k: int = 5) -> List[Dict]:
        logging.info("RAG: retrieval_input_query=%s", user_query)
        query_vec = embed_query(user_query)
        if not query_vec:
            return []

        conn = self.pg.get_connection()
        if not conn:
            return []

        vector_literal = self._to_vector_literal(query_vec)
        cfg = self.config

        stmt = sql.SQL(
            """
            SELECT id, {}, {}, {} <=> %s::vector AS distance
            FROM {}.{}
            ORDER BY {} <=> %s::vector
            LIMIT %s
            """
        ).format(
            sql.Identifier(cfg.document_column),
            sql.Identifier(cfg.metadata_column),
            sql.Identifier(cfg.vector_column),
            sql.Identifier(cfg.table_schema),
            sql.Identifier(cfg.table_name),
            sql.Identifier(cfg.vector_column),
        )

        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(stmt, (vector_literal, vector_literal, top_k))
                rows = cursor.fetchall()
                return [self._normalize_row(dict(row)) for row in rows]
        except Exception:
            logging.exception("RAG: semantic retrieval failed on public.langchain_pg_embedding.")
            return []
        finally:
            conn.close()

    def fetch_cars_by_names(self, names: List[str]) -> Tuple[List[Dict], List[str]]:
        found: List[Dict] = []
        missing: List[str] = []
        seen_ids = set()

        for name in names:
            row = self._fetch_one_by_name(name)
            if not row:
                missing.append(name)
                continue

            row_id = str(row.get("id", ""))
            if row_id and row_id in seen_ids:
                continue

            if row_id:
                seen_ids.add(row_id)
            found.append(row)

        return found, missing

    def _fetch_one_by_name(self, car_name: str) -> Optional[Dict]:
        conn = self.pg.get_connection()
        if not conn:
            return None

        cfg = self.config
        stmt = sql.SQL(
            """
            SELECT id, {}, {}
            FROM {}.{}
            WHERE {} ILIKE %s OR CAST({} AS TEXT) ILIKE %s
            ORDER BY
                CASE WHEN {} ILIKE %s THEN 0 ELSE 1 END,
                CHAR_LENGTH({}) ASC
            LIMIT 1
            """
        ).format(
            sql.Identifier(cfg.document_column),
            sql.Identifier(cfg.metadata_column),
            sql.Identifier(cfg.table_schema),
            sql.Identifier(cfg.table_name),
            sql.Identifier(cfg.document_column),
            sql.Identifier(cfg.metadata_column),
            sql.Identifier(cfg.document_column),
            sql.Identifier(cfg.document_column),
        )

        pattern = f"%{car_name}%"

        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(stmt, (pattern, pattern, pattern))
                row = cursor.fetchone()
                if not row:
                    return None
                return self._normalize_row(dict(row))
        except Exception:
            logging.exception("RAG: compare lookup failed on document/cmetadata search.")
            return None
        finally:
            conn.close()

    def _normalize_row(self, row: Dict) -> Dict:
        metadata = row.get(self.config.metadata_column)
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {"raw": str(metadata)}

        display_name = self._extract_display_name(row.get(self.config.document_column), metadata)

        return {
            "id": row.get("id"),
            "document": row.get(self.config.document_column),
            "cmetadata": metadata,
            "display_name": display_name,
            "distance": row.get("distance"),
        }

    def _extract_display_name(self, document: Optional[str], metadata: Dict) -> str:
        for key in self.config.metadata_name_keys:
            if key in metadata and metadata[key]:
                return str(metadata[key]).strip()

        if document:
            first_line = str(document).splitlines()[0].strip()
            if len(first_line) > 80:
                return first_line[:80] + "..."
            return first_line

        return "Unknown Car"
