"""
app/core/config.py
Graph RAG — application settings.

Semua path dan credential dikonfigurasi di sini,
sama persis dengan pola Hybrid RAG.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────
# Base directory  (project root — satu level di atas app/)
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings:
    # ── Directories ───────────────────────────────────────────
    UPLOAD_DIR:   Path = BASE_DIR / "data" / "uploads"
    MAPPINGS_DIR: Path = BASE_DIR / "data" / "mappings"
    META_DIR:     Path = BASE_DIR / "data" / "meta"

    # ── Neo4j ─────────────────────────────────────────────────
    NEO4J_URI:      str = os.environ.get("NEO4J_URI",      "bolt://127.0.0.1:7687")
    NEO4J_USER:     str = os.environ.get("NEO4J_USER",     "neo4j")
    NEO4J_PASSWORD: str = os.environ.get("NEO4J_PASSWORD", "password")
    NEO4J_DATABASE: str = os.environ.get("NEO4J_DATABASE", "rag2")
    # ── OpenAI ────────────────────────────────────────────────
    OPENAI_API_KEY: str | None = os.environ.get("OPENAI_API_KEY")
    LLM_MODEL:     str        = "gpt-5-mini"
    EMBEDDING_MODEL:   str        = "text-embedding-3-large"
    EMBEDDING_DIMENSIONS: int      = 3072

    def __init__(self) -> None:
        # Buat semua direktori yang dibutuhkan saat startup
        for d in (self.UPLOAD_DIR, self.MAPPINGS_DIR, self.META_DIR):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()