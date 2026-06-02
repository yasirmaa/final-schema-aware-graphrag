"""
app/models/schemas.py
Graph RAG — Pydantic models untuk semua request / response contract.

PERUBAHAN:
  - TokenUsage        : tambah embedding_tokens
  - EmbedStatus       : tambah ft_index_name + embedding_tokens
  - MappingStatus     : tambah mapping_tokens
  - QueryResponse     : ganti vector_enabled (bool) → search_mode (str)
                        tambah embedding_tokens di TokenUsage
  - Hapus QueryResponseV2 (digabung ke QueryResponse)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════
# UPLOAD
# ═══════════════════════════════════════════════════════════════

class UploadResponse(BaseModel):
    dataset_id: str
    filename:   str
    file_size:  int
    status:     str
    message:    str
    timestamp:  datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════════
# TOKEN TRACKING
# Didefinisikan sebelum Process agar bisa dipakai di status classes.
# ═══════════════════════════════════════════════════════════════

class TokenUsage(BaseModel):
    """
    Token usage dari satu atau lebih OpenAI API call.

    Semua nilai dari response.usage (ground truth API), bukan estimasi.

    Fields:
        prompt_tokens     — Σ LLM input tokens (semua steps)
        completion_tokens — Σ LLM output tokens (semua steps)
        embedding_tokens  — token embedding API (tidak ada split prompt/completion)
        total_tokens      — prompt + completion + embedding
        model             — model LLM yang digunakan
    """
    prompt_tokens:     int = 0
    completion_tokens: int = 0
    embedding_tokens:  int = 0   # dari response.usage.total_tokens embedding call
    total_tokens:      int = 0   # grand total: LLM + embedding
    model:             str = "gpt-4o-mini"


# ═══════════════════════════════════════════════════════════════
# PROCESS
# ═══════════════════════════════════════════════════════════════

class NormalizeStatus(BaseModel):
    status:        str
    list_count:    int            = 0
    total_records: int            = 0
    lists:         Dict[str, int] = {}
    warnings:      List[str]      = []
    message:       str            = ""


class MappingStatus(BaseModel):
    status:          str
    source:          str      = ""
    mode:            str      = ""
    # single-entity
    main_node:       Optional[str] = None
    related_nodes:   int           = 0
    # multi-entity
    entities:        List[str]  = []
    cross_relations: int        = 0
    warnings:        List[str]  = []
    message:         str        = ""
    # token tracking — 0 jika mapping dari cache atau override
    mapping_tokens:  int        = Field(
        default=0,
        description=(
            "Token LLM untuk generate mapping (ground truth API). "
            "Nol jika mapping dari cache atau override."
        ),
    )


class GraphBuildStatus(BaseModel):
    status:              str
    rebuilt:             bool = False
    total_nodes:         int  = 0
    total_relationships: int  = 0
    message:             str  = ""


class EmbedStatus(BaseModel):
    """Status proses build vector + fulltext embedding di Neo4j."""
    status:           str  # "success" | "failed" | "skipped"
    node_label:       str  = ""   # label node yang di-embed, misal "Country"
    vec_index_name:   str  = ""   # nama vector index, misal "vec_country"
    ft_index_name:    str  = ""   # nama fulltext index, misal "ft_country"
    total_embedded:   int  = 0    # jumlah node yang berhasil di-embed
    embedding_tokens: int  = Field(
        default=0,
        description="Token embedding API saat indexing (ground truth API).",
    )
    message:          str  = ""


class ProcessRequest(BaseModel):
    rebuild_graph:    bool           = Field(True,  description="Rebuild Neo4j graph dari awal")
    build_vectors:    bool           = Field(True,  description="Build vector + fulltext index setelah graph")
    mapping_override: Optional[dict] = Field(None,  description="Mapping custom — skip LLM generation")

    model_config = {"json_schema_extra": {
        "example": {
            "rebuild_graph":    True,
            "build_vectors":    True,
            "mapping_override": None,
        }
    }}


class ProcessResponse(BaseModel):
    dataset_id:     str
    normalize:      NormalizeStatus
    mapping:        MappingStatus
    graph:          GraphBuildStatus
    embed:          EmbedStatus
    overall_status: str                   # "success" | "partial" | "failed"
    elapsed_sec:    float
    message:        str      = ""
    timestamp:      datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════════
# QUERY
# ═══════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    dataset_id: str = Field(..., description="dataset_id yang dikembalikan oleh /upload")
    query:      str = Field(..., description="Pertanyaan dalam bahasa natural")

    model_config = {"json_schema_extra": {
        "example": {
            "dataset_id": "abc123def456",
            "query":      "Sebutkan 3 negara dengan populasi terbesar di Asia.",
        }
    }}


class QueryResponse(BaseModel):
    """
    Response unified untuk semua jenis query.

    search_mode menunjukkan strategi retrieval yang dipilih LLM:
      "structural" — pure Cypher (agregasi, filter, relasi)
      "vector"     — vector search (semantik/konseptual)
      "fulltext"   — fulltext search (keyword/exact name)
      "hybrid"     — UNION vector + fulltext dengan RRF

    tokens.total_tokens = embedding_tokens + prompt_tokens + completion_tokens
    (semua dari response.usage OpenAI API, bukan estimasi)
    """
    dataset_id:   str
    query:        str
    answer:       str
    cypher_query: str      = ""
    latency_ms:   float
    search_mode:  str      = Field(
        default="",
        description="Strategi retrieval: structural|vector|fulltext|hybrid",
    )
    tokens:       Optional[TokenUsage] = None
    contexts:     List[str]            = []
    timestamp:    datetime             = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════════
# DATASET INFO
# ═══════════════════════════════════════════════════════════════

class DatasetInfo(BaseModel):
    dataset_id:   str
    filename:     str
    status:       str
    created_at:   datetime
    processed_at: Optional[datetime]       = None
    meta:         Dict[str, Any]           = {}
    mapping:      Optional[Dict[str, Any]] = None


# ═══════════════════════════════════════════════════════════════
# DATASETS LIST
# ═══════════════════════════════════════════════════════════════

class DatasetSummary(BaseModel):
    dataset_id:   str
    filename:     str
    status:       str
    created_at:   datetime
    processed_at: Optional[datetime] = None


class DatasetListResponse(BaseModel):
    total:    int
    datasets: List[DatasetSummary]