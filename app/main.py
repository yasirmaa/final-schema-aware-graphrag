"""
main.py
Graph RAG — FastAPI entry point.

Jalankan:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

app = FastAPI(
    title       = "Hybrid RAG API",
    description = "JSON → Knowledge Graph with Vector Index → Natural Language Query via NL2Cypher",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["health"])
async def root():
    return {
        "service": "Hybrid RAG API",
        "version": "1.0.0",
        "docs":    "/docs",
    }


@app.get("/health", tags=["health"])
async def health():
    return {"status": "ok"}