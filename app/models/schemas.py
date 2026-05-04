"""
app/models/schemas.py
Graph RAG — Pydantic models untuk semua request / response contract.

[v2] Tambahan:
  - EmbedStatus: status proses vector embedding
  - ProcessRequest.build_vectors: flag untuk build/skip embedding step
  - ProcessResponse.embed: embed status di response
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
# PROCESS
# ═══════════════════════════════════════════════════════════════

class NormalizeStatus(BaseModel):
    status:        str
    list_count:    int       = 0
    total_records: int       = 0
    lists:         Dict[str, int] = {}
    warnings:      List[str] = []
    message:       str       = ""


class MappingStatus(BaseModel):
    status:          str
    source:          str       = ""
    mode:            str       = ""
    # single-entity
    main_node:       Optional[str]  = None
    related_nodes:   int            = 0
    # multi-entity
    entities:        List[str]  = []
    cross_relations: int        = 0
    warnings:        List[str]  = []
    message:         str        = ""


class GraphBuildStatus(BaseModel):
    status:              str
    rebuilt:             bool = False
    total_nodes:         int  = 0
    total_relationships: int  = 0
    message:             str  = ""


class EmbedStatus(BaseModel):
    """Status proses build vector embedding di Neo4j."""
    status:          str   # "success" | "failed" | "skipped"
    node_label:      str   = ""   # label node yang di-embed, misal "Country"
    index_name:      str   = ""   # nama vector index, misal "vec_country"
    total_embedded:  int   = 0    # jumlah node yang berhasil di-embed
    message:         str   = ""


class ProcessResponse(BaseModel):
    dataset_id:     str
    normalize:      NormalizeStatus
    mapping:        MappingStatus
    graph:          GraphBuildStatus
    embed:          EmbedStatus           # ← baru: status embedding
    overall_status: str                   # "success" | "partial" | "failed"
    elapsed_sec:    float
    message:        str     = ""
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


class TokenUsage(BaseModel):
    prompt_tokens:     int
    completion_tokens: int
    total_tokens:      int
    model:             str = "gpt-4o-mini"


class QueryResponse(BaseModel):
    dataset_id:     str
    query:          str
    answer:         str
    cypher_query:   str     = ""
    latency_ms:     float
    tokens:         Optional[TokenUsage] = None
    vector_enabled: bool    = False       # ← baru: apakah vector search digunakan
    timestamp:      datetime = Field(default_factory=datetime.now)
    contexts:       List[str] = []


class QueryResponseV2(BaseModel):
    answer:         str
    vector_enabled: bool       = False    # ← baru
    contexts:       List[str]  = []


# ═══════════════════════════════════════════════════════════════
# DATASET INFO
# ═══════════════════════════════════════════════════════════════

class DatasetInfo(BaseModel):
    dataset_id:   str
    filename:     str
    status:       str
    created_at:   datetime
    processed_at: Optional[datetime] = None
    meta:         Dict[str, Any]          = {}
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


# ═══════════════════════════════════════════════════════════════
# PROCESS REQUEST
# ═══════════════════════════════════════════════════════════════

class ProcessRequest(BaseModel):
    rebuild_graph:    bool           = Field(True,  description="Rebuild Neo4j graph dari awal")
    build_vectors:    bool           = Field(True,  description="Build vector embeddings setelah graph (butuh rebuild_graph=true atau graph sudah ada)")
    mapping_override: Optional[dict] = Field(None,  description="Mapping custom — skip LLM generation")

    model_config = {"json_schema_extra": {
        "example": {
            "rebuild_graph":    True,
            "build_vectors":    True,
            "mapping_override": None,
        }
    }}