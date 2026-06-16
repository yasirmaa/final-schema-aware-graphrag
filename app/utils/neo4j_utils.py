"""
app/utils/neo4j_utils.py
Path helpers, disk I/O, dan Neo4j utilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.core.config import settings


# ═══════════════════════════════════════════════════════════════
# PATH HELPERS
# ═══════════════════════════════════════════════════════════════

def upload_dir(dataset_id: str) -> Path:
    return settings.UPLOAD_DIR / dataset_id


def mapping_path(dataset_id: str) -> Path:
    return settings.MAPPINGS_DIR / f"{dataset_id}_mapping.json"


def meta_path(dataset_id: str) -> Path:
    return settings.META_DIR / f"{dataset_id}_meta.json"


# ═══════════════════════════════════════════════════════════════
# DISK I/O
# ═══════════════════════════════════════════════════════════════

def save_meta(dataset_id: str, meta: dict) -> None:
    with open(meta_path(dataset_id), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)


def load_meta(dataset_id: str) -> dict:
    path = meta_path(dataset_id)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' tidak ditemukan.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_mapping(dataset_id: str) -> dict:
    path = mapping_path(dataset_id)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Mapping untuk dataset '{dataset_id}' belum ada.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_file(dataset_id: str) -> Any:
    d = upload_dir(dataset_id)
    if not d.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Direktori upload untuk dataset '{dataset_id}' tidak ditemukan.",
        )
    json_files = list(d.glob("*.json"))
    if not json_files:
        raise HTTPException(
            status_code=404,
            detail=f"Tidak ada file JSON di direktori dataset '{dataset_id}'.",
        )
    with open(json_files[0], "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════
# NEO4J
# ═══════════════════════════════════════════════════════════════

def count_neo4j() -> tuple[int, int]:
    """Hitung total node dan relationship di Neo4j. Return (0, 0) jika gagal."""
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        with driver.session(database=settings.NEO4J_DATABASE) as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"] # type: ignore
            rels  = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"] # type: ignore
        driver.close()
        return int(nodes), int(rels)
    except Exception:
        return 0, 0