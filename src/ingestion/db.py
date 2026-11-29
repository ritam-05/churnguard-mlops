import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg2
from dotenv import load_dotenv


load_dotenv()

logger = logging.getLogger("churnguard.db")

DEFAULT_SCHEMA_PATH = Path("database/schema.sql")


def get_db_url() -> str:
    """Retrieve SUPABASE_DB_URL from environment variables."""
    db_url = os.getenv("SUPABASE_DB_URL", "").strip()
    if not db_url or "YOUR_PASSWORD" in db_url:
        raise ValueError(
            "SUPABASE_DB_URL is not configured in the environment. "
            "Set it in .env (for local use) or in GitHub Secrets / Render env vars."
        )
    return db_url


@contextmanager
def get_db_connection(db_url: str | None = None) -> Iterator[psycopg2.extensions.connection]:
    """Yield a transactional psycopg2 connection and ensure clean close."""
    resolved_url = db_url or get_db_url()
    conn = psycopg2.connect(resolved_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def apply_schema(schema_path: Path = DEFAULT_SCHEMA_PATH, db_url: str | None = None) -> None:
    """Execute database/schema.sql against PostgreSQL to create tables, indexes, and functions."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found at '{schema_path}'.")

    sql_text = schema_path.read_text(encoding="utf-8")
    with get_db_connection(db_url=db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
    logger.info("Applied database schema from %s successfully.", schema_path)


def verify_tables_exist(db_url: str | None = None) -> list[str]:
    """Return all user table names in the public schema."""
    query = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name;
    """
    with get_db_connection(db_url=db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    return [r[0] for r in rows]