from pathlib import Path
import logging
import os

from dotenv import load_dotenv
from psycopg2 import sql

from pg_client import PostgresClient

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


class DatabaseManager:
    def __init__(self, pg_client=None):
        self.pg = pg_client or PostgresClient()
        self.log_schema = os.getenv("PG_LOG_SCHEMA", "public")
        self.log_table = os.getenv("PG_LOG_TABLE", "request_logs")

    def get_connection(self):
        """Compatibility helper for tests and diagnostics."""
        return self.pg.get_connection()

    def ensure_request_logs_table(self) -> bool:
        conn = self.pg.get_connection()
        if not conn:
            return False

        stmt = sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.{} (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT,
                chat_id BIGINT,
                username TEXT,
                request_type VARCHAR(32) NOT NULL,
                user_message TEXT,
                llm_response TEXT,
                response_time_ms INTEGER,
                status VARCHAR(32) NOT NULL,
                error_msg TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        ).format(sql.Identifier(self.log_schema), sql.Identifier(self.log_table))

        try:
            with conn.cursor() as cursor:
                cursor.execute(stmt)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            logging.exception("PG LOG: failed to ensure request_logs table.")
            return False
        finally:
            conn.close()

    def log_request(
        self,
        user_id,
        chat_id,
        username,
        request_type,
        user_message,
        llm_response=None,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        response_time_ms=None,
        status="pending",
        error_msg=None,
    ):
        conn = self.pg.get_connection()
        if not conn:
            return False

        stmt = sql.SQL(
            """
            INSERT INTO {}.{}
            (user_id, chat_id, username, request_type, user_message,
             llm_response, response_time_ms, status, error_msg)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
        ).format(sql.Identifier(self.log_schema), sql.Identifier(self.log_table))

        values = (
            user_id,
            chat_id,
            username,
            request_type,
            user_message,
            llm_response,
            response_time_ms,
            status,
            error_msg,
        )

        try:
            with conn.cursor() as cursor:
                cursor.execute(stmt, values)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            logging.exception("PG LOG: failed to insert log record.")
            return False
        finally:
            conn.close()


# Global db manager instance for import by chatbot.py
db = DatabaseManager()