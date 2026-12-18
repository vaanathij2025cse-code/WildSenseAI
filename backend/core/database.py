"""Lightweight SQLite database connection and health check utilities."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("wildsense.database")


def init_database(db_path: Path) -> None:
    """Ensure the SQLite database file and parent directory can be initialized."""
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)

    with get_db_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.commit()
    logger.info("SQLite database initialized at %s", db_path)


@contextmanager
def get_db_connection(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Yield a configured SQLite connection and guarantee closure."""
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def check_database_health(db_path: Path) -> tuple[bool, str]:
    """Verify SQLite connectivity with a lightweight read query."""
    try:
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        with get_db_connection(db_path) as conn:
            conn.execute("SELECT 1;").fetchone()
        return True, "ok"
    except sqlite3.Error as exc:
        logger.exception("SQLite health check failed")
        return False, str(exc)
