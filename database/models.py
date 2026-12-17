"""SQLAlchemy models corresponding to design doc section 9 (Database Design)."""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import String, Float, Integer, DateTime, ForeignKey, Boolean, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


class Speaker(Base):
    __tablename__ = "speakers"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String, nullable=False)
    embedding_id: Mapped[str] = mapped_column(String, nullable=False)  # ref into vector store
    created_date: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    # Number of recordings that have contributed to this speaker's stored
    # embedding (initial enrollment + any later add-samples calls). Needed
    # to correctly WEIGHT the running average -- without it, adding one new
    # sample to a profile built from 5 recordings would incorrectly count
    # as 50% of the profile instead of ~17%.
    sample_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)


class Call(Base):
    __tablename__ = "calls"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String, nullable=False)
    duration: Mapped[float] = mapped_column(Float, default=0.0)
    processing_time: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String, default="pending")  # pending/completed/failed
    # Path to the permanently-saved WAV for this call, so it can be played
    # back later (e.g. from search results) instead of only working while
    # the file is still in the current browser session's memory.
    audio_path: Mapped[str | None] = mapped_column(String, nullable=True)

    results: Mapped[list["Result"]] = relationship(back_populates="call")


class Result(Base):
    __tablename__ = "results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    call_id: Mapped[str] = mapped_column(String, ForeignKey("calls.id"), nullable=False)
    speaker_label: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float] = mapped_column(Float, default=0.0)
    overlap_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str] = mapped_column(String, default="v1")

    # --- NEW TRANSCRIPTION & TRANSLATION COLUMNS ---
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    translation: Mapped[str | None] = mapped_column(Text, nullable=True)
    
    call: Mapped["Call"] = relationship(back_populates="results")