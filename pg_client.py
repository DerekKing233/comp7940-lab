import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


@dataclass
class PostgresConfig:
    host: Optional[str]
    port: int
    database: Optional[str]
    user: Optional[str]
    password: Optional[str]
    sslmode: str
    sslrootcert: Optional[str]

    @classmethod
    def from_env(cls):
        return cls(
            host=os.getenv("PG_HOST"),
            port=int(os.getenv("PG_PORT", "5432")),
            database=os.getenv("PG_DATABASE"),
            user=os.getenv("PG_USER"),
            password=os.getenv("PG_PASSWORD"),
            sslmode=os.getenv("PG_SSLMODE", "require"),
            sslrootcert=os.getenv("PG_SSLROOTCERT"),
        )

    def is_ready(self) -> bool:
        return all([self.host, self.database, self.user, self.password])


class PostgresClient:
    def __init__(self, config: Optional[PostgresConfig] = None):
        self.config = config or PostgresConfig.from_env()

    def _resolve_sslrootcert(self) -> Optional[str]:
        cert = self.config.sslrootcert
        if not cert:
            return None

        cert_path = Path(cert)
        if cert_path.is_absolute() and cert_path.exists():
            return str(cert_path)

        # Try current working directory first.
        cwd_candidate = (Path.cwd() / cert_path).resolve()
        if cwd_candidate.exists():
            return str(cwd_candidate)

        # Then try project directory (same dir as this file).
        project_candidate = (Path(__file__).resolve().parent / cert_path).resolve()
        if project_candidate.exists():
            return str(project_candidate)

        logging.warning(
            "PG: sslrootcert file not found at %s (cwd/project).",
            cert,
        )
        return cert

    def get_connection(self):
        if not self.config.is_ready():
            logging.warning("PG: missing PostgreSQL env vars, skip DB operations.")
            return None

        kwargs = {
            "host": self.config.host,
            "port": self.config.port,
            "dbname": self.config.database,
            "user": self.config.user,
            "password": self.config.password,
            "sslmode": self.config.sslmode,
        }

        resolved_cert = self._resolve_sslrootcert()
        if resolved_cert:
            kwargs["sslrootcert"] = resolved_cert

        try:
            return psycopg2.connect(**kwargs)
        except Exception:
            logging.exception("PG: connection failed.")
            return None

    def fetch_all(self, query: str, params=None):
        conn = self.get_connection()
        if not conn:
            return []

        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, params)
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception:
            logging.exception("PG: fetch_all failed.")
            return []
        finally:
            conn.close()

    def execute(self, query: str, params=None) -> bool:
        conn = self.get_connection()
        if not conn:
            return False

        try:
            with conn.cursor() as cursor:
                cursor.execute(query, params)
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            logging.exception("PG: execute failed.")
            return False
        finally:
            conn.close()