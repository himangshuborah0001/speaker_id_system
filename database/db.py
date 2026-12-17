"""
Database session management. Defaults to a local SQLite file so the project
runs out of the box; point DATABASE_URL at Postgres for production
(e.g. postgresql+psycopg2://user:pass@host:5432/speakerdb).
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./speaker_id.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    _migrate_add_missing_columns()


def _migrate_add_missing_columns() -> None:
    """
    Base.metadata.create_all() only creates tables that don't exist yet --
    it does NOT add new columns to an existing table. Speaker.sample_count
    and Call.audio_path are both new, so any speaker_id.db created before
    either change needs the column(s) added manually, or lookups/inserts
    will fail with "no such column".
    """
    from sqlalchemy import inspect, text

    inspector = inspect(engine)

    if "speakers" in inspector.get_table_names():
        existing_speaker_columns = {col["name"] for col in inspector.get_columns("speakers")}
        if "sample_count" not in existing_speaker_columns:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE speakers ADD COLUMN sample_count INTEGER DEFAULT 1"))
                conn.commit()

    if "calls" in inspector.get_table_names():
        existing_call_columns = {col["name"] for col in inspector.get_columns("calls")}
        if "audio_path" not in existing_call_columns:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE calls ADD COLUMN audio_path VARCHAR"))
                conn.commit()


@contextmanager
def get_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
