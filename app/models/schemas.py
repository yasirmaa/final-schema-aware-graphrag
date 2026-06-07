"""
app/models/schemas.py
Graph RAG — Pydantic models untuk semua request / response contract.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════
# TOKEN TRACKING
# ═══════════════════════════════════════════════════════════════

class TokenUsage(BaseModel):
    """
    Akumulasi token dari semua OpenAI API call dalam satu pipeline/query.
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
    embedding_tokens:  int = 0
    total_tokens:      int = 0
    model:             str = "gpt-4o-mini"


# ═══════════════════════════════════════════════════════════════
# UPLOAD + PROCESS (digabung jadi satu endpoint /upload)
# ═══════════════════════════════════════════════════════════════

class UploadInfo(BaseModel):
    """Info file yang berhasil diupload."""
    dataset_id: str
    filename:   str
    file_size:  int
    records:    int   # jumlah item dalam array JSON


class NormalizeStatus(BaseModel):
    status:        str
    list_count:    int            = 0
    total_records: int            = 0
    lists:         Dict[str, int] = {}
    warnings:      List[str]      = []
    message:       str            = ""


class MappingStatus(BaseModel):
    status:          str
    source:          str      = ""   # "llm" | "cached" | "override"
    mode:            str      = ""   # "single-entity" | "multi-entity"
    # single-entity
    main_node:       Optional[str] = None
    related_nodes:   int           = 0
    # multi-entity
    entities:        List[str] = []
    cross_relations: int       = 0
    warnings:        List[str] = []
    message:         str       = ""
    mapping_tokens:  int       = Field(
        default=0,
        description="Token LLM untuk generate mapping. Nol jika dari cache atau override.",
    )


class GraphBuildStatus(BaseModel):
    status:              str
    rebuilt:             bool = False
    total_nodes:         int  = 0
    total_relationships: int  = 0
    message:             str  = ""


class EmbedStatus(BaseModel):
    """Status proses build vector + fulltext embedding di Neo4j."""
    status:           str
    node_label:       str = ""
    vec_index_name:   str = ""
    ft_index_name:    str = ""
    total_embedded:   int = 0
    embedding_tokens: int = Field(
        default=0,
        description="Token embedding API saat indexing (ground truth API).",
    )
    message: str = ""


class UploadProcessRequest(BaseModel):
    """
    Parameter opsional untuk endpoint POST /upload.
    Semua True secara default — pipeline langsung full dijalankan.
    """
    rebuild_graph:    bool           = Field(True,  description="Rebuild Neo4j graph dari awal")
    build_vectors:    bool           = Field(True,  description="Build vector + fulltext index")
    mapping_override: Optional[dict] = Field(None,  description="Mapping custom — skip LLM generation")

    model_config = {"json_schema_extra": {
        "example": {
            "rebuild_graph":    True,
            "build_vectors":    True,
            "mapping_override": None,
        }
    }}


class UploadProcessResponse(BaseModel):
    """
    Response gabungan dari endpoint POST /upload.
    Mencakup info file + hasil full pipeline ingest.
    """
    # Upload info
    upload:      UploadInfo

    # Pipeline steps
    normalize:   NormalizeStatus
    mapping:     MappingStatus
    graph:       GraphBuildStatus
    embed:       EmbedStatus

    # Summary
    overall_status: str    # "success" | "partial" | "failed"
    elapsed_sec:    float
    message:        str      = ""
    latency_ms:     Optional[float] = None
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
    cypher_query: str  = ""
    latency_ms:   float
    search_mode:  str  = Field(
        default="",
        description="Strategi retrieval: structural|vector|fulltext|hybrid",
    )
    tokens:   Optional[TokenUsage] = None
    contexts: List[str]            = []
    timestamp: datetime            = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════════
# DATASET INFO & LIST
# ═══════════════════════════════════════════════════════════════

class DatasetInfo(BaseModel):
    dataset_id:   str
    filename:     str
    status:       str
    created_at:   datetime
    processed_at: Optional[datetime]       = None
    meta:         Dict[str, Any]           = {}
    mapping:      Optional[Dict[str, Any]] = None


class DatasetSummary(BaseModel):
    dataset_id:   str
    filename:     str
    status:       str
    created_at:   datetime
    processed_at: Optional[datetime] = None


class DatasetListResponse(BaseModel):
    total:    int
    datasets: List[DatasetSummary]