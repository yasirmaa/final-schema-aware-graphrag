"""
app/main.py
Graph RAG — FastAPI entry point.

Jalankan:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8003
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown logic."""
    print("\n" + "="*60)
    print("  Hybrid RAG API — Neo4j + Vector Index")
    print("="*60)
    print(f"  Neo4j URI       : {settings.NEO4J_URI}")
    print(f"  LLM Model       : {settings.LLM_MODEL}")
    print(f"  Embed Model     : {settings.EMBEDDING_MODEL}")
    print(f"  Dimensions      : {settings.EMBEDDING_DIMENSIONS}")
    print("  Docs URL        : http://localhost:8003/docs")
    print("="*60 + "\n")
    
    yield
    
    print("\n🛑 Hybrid RAG API shutdown.")


app = FastAPI(
    title       = "Hybrid RAG API",
    description = (
        "Schema-Aware Hybrid RAG: JSON → Knowledge Graph (Neo4j) + "
        "Vector Index → Natural Language Query via NL2Cypher"
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

app.include_router(router, prefix="/api/v1")


# ── GET / ──────────────────────────────────────────────────────

@app.get("/", tags=["health"])
async def root():
    return {
        "service": "Hybrid RAG API",
        "version": "1.0.0",
        "docs":    "/docs",
    }


# ── GET /health ────────────────────────────────────────────────

@app.get("/health", tags=["health"])
async def health():
    """
    Health check menyeluruh:
      - Koneksi Neo4j (latency + versi + node/rel count)
      - Model dan embedding yang digunakan
      - Status OpenAI API key
    """

    # ── Neo4j check ───────────────────────────────────────────
    neo4j_status: dict = {"connected": False}
    try:
        from neo4j import GraphDatabase

        t0     = time.perf_counter()
        driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        with driver.session(database=settings.NEO4J_DATABASE) as session:
            # Versi Neo4j
            neo4j_version = session.run(
                "CALL dbms.components() YIELD name, versions "
                "WHERE name = 'Neo4j Kernel' RETURN versions[0] AS version" 
            ).single()["version"]  # type: ignore

            # Statistik graph
            nodes = session.run(
                "MATCH (n) RETURN count(n) AS c"
            ).single()["c"] # type: ignore

            rels = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS c"
            ).single()["c"] # type: ignore

            # Vector indexes yang aktif
            vec_indexes = [
                row["name"]
                for row in session.run(
                    "SHOW VECTOR INDEXES YIELD name RETURN name"
                )
            ]

            # Fulltext indexes yang aktif
            ft_indexes = [
                row["name"]
                for row in session.run(
                    "SHOW FULLTEXT INDEXES YIELD name RETURN name"
                )
            ]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        driver.close()

        neo4j_status = {
            "connected":    True,
            "version":      neo4j_version,
            "uri":          settings.NEO4J_URI,
            "latency_ms":   latency_ms,
            "graph": {
                "nodes":         nodes,
                "relationships": rels,
            },
            "indexes": {
                "vector":   vec_indexes,
                "fulltext": ft_indexes,
            },
        }

    except Exception as exc:
        neo4j_status = {
            "connected": False,
            "uri":       settings.NEO4J_URI,
            "error":     str(exc),
        }

    # ── OpenAI API key check ───────────────────────────────────
    api_key_ok = bool(settings.OPENAI_API_KEY)

    # ── Overall status ─────────────────────────────────────────
    overall = "ok" if (neo4j_status["connected"] and api_key_ok) else "degraded"

    return {
        "status":  overall,
        "neo4j":   neo4j_status,
        "models": {
            "llm": {
                "provider": "openai",
                "model":    settings.LLM_MODEL,
                "api_key":  "set" if api_key_ok else "missing",
            },
            "embedding": {
                "provider":   "openai",
                "model":      settings.EMBEDDING_MODEL,
                "dimensions": settings.EMBEDDING_DIMENSIONS,
            },
        },
    }