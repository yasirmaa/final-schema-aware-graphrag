"""
app/api/routes.py
Graph RAG — endpoint definitions only.

Endpoints:
    POST   /upload               — Upload JSON + full pipeline ingest
    POST   /query                — NL query via NL2Cypher + Adaptive Retrieval
    GET    /dataset/{dataset_id} — Info + mapping dataset
    GET    /datasets             — List semua dataset
    DELETE /dataset/{dataset_id} — Hapus dari disk
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime
from app.core.config import settings

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.models.schemas import (
    DatasetInfo,
    DatasetListResponse,
    DatasetSummary,
    QueryRequest,
    QueryResponse,
    TokenUsage,
    UploadProcessResponse,
)
from app.services.pipeline import (
    resolve_overall_status,
    step_build_graph,
    step_embed,
    step_mapping,
    step_normalize,
)
from app.services.query_service import run_kg_query
from app.utils.neo4j_utils import (
    load_json_file,
    load_mapping,
    load_meta,
    mapping_path,
    meta_path,
    save_meta,
    upload_dir,
)

router = APIRouter()


# ── POST /upload ───────────────────────────────────────────────

@router.post(
    "/upload",
    response_model=UploadProcessResponse,
    summary="Upload JSON + jalankan full pipeline ingest",
)
async def upload_and_process(
    file:             UploadFile  = File(...),
    rebuild_graph:    bool        = Form(True),
    build_vectors:    bool        = Form(True),
    mapping_override: str | None  = Form(None),
):
    """
    Upload file JSON dan langsung jalankan full pipeline:

    1. **Parse** — JSON array / NDJSON → list of dicts
    2. **Normalize** — flatten nested JSON, amankan schema
    3. **Mapping** — extract schema via genson → generate KG mapping via LLM
    4. **Build Graph** — insert semua node + relasi ke Neo4j
    5. **Embed** — build vector index (HNSW) + fulltext index (BM25) + embed semua node

    Parameter:
    - `file`             — file .json (multipart/form-data)
    - `rebuild_graph`    — clear Neo4j + rebuild dari awal (default: true)
    - `build_vectors`    — build/rebuild vector & fulltext index (default: true)
    - `mapping_override` — JSON string mapping custom, skip LLM generation (opsional)
    """
    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Hanya file .json yang diterima.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File yang diupload kosong.")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        try:
            lines  = content.decode("utf-8").splitlines()
            parsed = [json.loads(line) for line in lines if line.strip()]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"JSON tidak valid: {exc}")

    if not isinstance(parsed, (dict, list)):
        raise HTTPException(status_code=422, detail="Root JSON harus berupa Object {...} atau Array of Objects [{...}].")

    override_dict: dict | None = None
    if mapping_override:
        try:
            override_dict = json.loads(mapping_override)
        except Exception:
            raise HTTPException(status_code=422, detail="mapping_override bukan JSON valid.")

    normalized_content = json.dumps(parsed).encode("utf-8")
    dataset_id         = uuid.uuid4().hex[:8]
    d                  = upload_dir(dataset_id)
    d.mkdir(parents=True, exist_ok=True)

    with open(d / file.filename, "wb") as f:
        f.write(normalized_content)

    meta: dict = {
        "dataset_id":     dataset_id,
        "filename":       file.filename,
        "file_size":      len(normalized_content),
        "records":        len(parsed) if isinstance(parsed, list) else 1,
        "status":         "uploading",
        "created_at":     datetime.now().isoformat(),
        "processed_at":   None,
        "mapping_mode":   "",
        "mapping_tokens": 0,
        "vec_index_name": None,
        "ft_index_name":  None,
        "node_label":     None,
    }
    save_meta(dataset_id, meta)

    print(f"\n📁 Upload   | {file.filename} | {len(normalized_content)} bytes | dataset={dataset_id}")

    t_total = time.time()

    # ── Step 1: Normalize ────────────────────────────────────
    t0 = time.time()
    try:
        normalize_status, normalized_data, schemas = step_normalize(
            dataset_id, load_json_file(dataset_id)
        )
    except HTTPException:
        raise
    except Exception as exc:
        meta["status"] = "failed"
        save_meta(dataset_id, meta)
        raise HTTPException(status_code=500, detail=f"Normalisasi gagal: {exc}")
    normalize_status.latency_ms = round((time.time() - t0) * 1000, 2)

    # ── Step 2: Mapping ──────────────────────────────────────
    t0 = time.time()
    try:
        mapping_status, mapping = step_mapping(dataset_id, schemas, override_dict)
    except HTTPException:
        raise
    except Exception as exc:
        meta["status"] = "failed"
        save_meta(dataset_id, meta)
        raise HTTPException(status_code=500, detail=f"Pembuatan mapping gagal: {exc}")
    mapping_status.latency_ms = round((time.time() - t0) * 1000, 2)

    # ── Step 3: Build Graph ──────────────────────────────────
    t0 = time.time()
    graph_status = step_build_graph(dataset_id, normalized_data, mapping, rebuild_graph)
    graph_status.latency_ms = round((time.time() - t0) * 1000, 2)

    # ── Step 4: Embed ────────────────────────────────────────
    t0 = time.time()
    embed_status, vec_index_name, ft_index_name, node_label = step_embed(
        dataset_id, mapping, graph_status, build_vectors, meta
    )
    embed_status.latency_ms = round((time.time() - t0) * 1000, 2)

    overall, msg = resolve_overall_status(
        normalize_status, mapping_status, graph_status, embed_status
    )

    total_latency_ms = round((time.time() - t_total) * 1000, 2)

    meta.update({
        "status":       "processed" if overall != "failed" else "failed",
        "processed_at": datetime.now().isoformat(),
        "normalize": {
            "list_count":    normalize_status.list_count,
            "total_records": normalize_status.total_records,
        },
        "mapping_mode":   mapping_status.mode,
        "mapping_tokens": mapping_status.mapping_tokens,
        "vec_index_name": vec_index_name,
        "ft_index_name":  ft_index_name,
        "node_label":     node_label,
    })
    save_meta(dataset_id, meta)

    print(f"{'─'*55}")
    print(f"✅ Done     | status={overall} | latency={total_latency_ms}ms | dataset={dataset_id}")
    print(f"{'─'*55}\n")

    return UploadProcessResponse(
        dataset_id = dataset_id,
        filename   = file.filename,
        file_size  = len(normalized_content),
        records    = meta["records"],
        normalize  = normalize_status,
        mapping    = mapping_status,
        graph      = graph_status,
        embed      = embed_status,
        status     = overall,
        latency_ms = total_latency_ms,
        message    = msg,
    )

# ── POST /query ────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Natural language query — adaptive retrieval",
)
async def query_dataset(req: QueryRequest):
    """
    Jalankan pertanyaan NL terhadap Knowledge Graph.

    Engine memilih strategi retrieval secara otomatis:
      - **structural**  — pure Cypher (agregasi, filter, relasi antar node)
      - **vector**      — semantic similarity (embedding cosine)
      - **fulltext**    — keyword BM25
      - **hybrid**      — UNION vector + fulltext + RRF manual

    Token breakdown:
      `tokens.embedding_tokens`  — embed query
      `tokens.prompt_tokens`     — Σ LLM prompt semua steps
      `tokens.completion_tokens` — Σ LLM completion
      `tokens.total_tokens`      — semua di atas
    """
    meta = load_meta(req.dataset_id)
    if meta.get("status") != "processed":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Dataset belum diproses (status='{meta.get('status')}'). "
                "Upload dataset terlebih dahulu via POST /upload."
            ),
        )

    t_start = time.time()

    try:
        answer, cypher, tokens, contexts, search_mode = run_kg_query(
            mapping        = load_mapping(req.dataset_id),
            query          = req.query,
            vec_index_name = meta.get("vec_index_name"),
            ft_index_name  = meta.get("ft_index_name"),
            node_label     = meta.get("node_label"),
        )
        elapsed_ms = round((time.time() - t_start) * 1000, 2)

        print(f"\n{'='*60}")
        print(f"QUERY       : {req.query}")
        print(f"MODE        : {search_mode}")
        print(f"VEC INDEX   : {meta.get('vec_index_name') or 'N/A'}")
        print(f"FT INDEX    : {meta.get('ft_index_name')  or 'N/A'}")
        print(f"ANSWER      : {answer[:200]}{'...' if len(answer) > 200 else ''}")
        print(
            f"TOKENS      : total={tokens['total_tokens']} "
            f"(embed={tokens['embedding_tokens']}, "
            f"prompt={tokens['prompt_tokens']}, "
            f"completion={tokens['completion_tokens']})"
        )
        print(f"LATENCY     : {elapsed_ms:.0f}ms")
        print(f"{'='*60}\n")

        return QueryResponse(
            dataset_id   = req.dataset_id,
            query        = req.query,
            answer       = answer,
            cypher_query = cypher,
            latency_ms   = elapsed_ms,
            search_mode  = search_mode,
            tokens       = TokenUsage(
                prompt_tokens     = tokens.get("prompt_tokens",     0),
                completion_tokens = tokens.get("completion_tokens", 0),
                embedding_tokens  = tokens.get("embedding_tokens",  0),
                total_tokens      = tokens.get("total_tokens",      0),
                model             = settings.LLM_MODEL,
            ),
            total_tokens = tokens.get("total_tokens", 0),
            contexts = contexts,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query gagal: {exc}")


# ── GET /dataset/{dataset_id} ──────────────────────────────────

@router.get(
    "/dataset/{dataset_id}",
    response_model=DatasetInfo,
    summary="Get info & mapping dataset",
)
async def get_dataset(dataset_id: str):
    """Ambil metadata, info normalisasi, mapping, dan index info untuk satu dataset."""
    meta = load_meta(dataset_id)

    return DatasetInfo(
        dataset_id   = meta["dataset_id"],
        filename     = meta["filename"],
        status       = meta["status"],
        created_at   = datetime.fromisoformat(meta["created_at"]),
        processed_at = (
            datetime.fromisoformat(meta["processed_at"])
            if meta.get("processed_at") else None
        ),
        meta = {
            "records":        meta.get("records",        0),
            "list_count":     meta.get("normalize", {}).get("list_count",    0),
            "total_records":  meta.get("normalize", {}).get("total_records", 0),
            "mapping_mode":   meta.get("mapping_mode",   ""),
            "mapping_tokens": meta.get("mapping_tokens", 0),
            "vec_index_name": meta.get("vec_index_name"),
            "ft_index_name":  meta.get("ft_index_name"),
            "node_label":     meta.get("node_label"),
        },
        mapping = load_mapping(dataset_id) if mapping_path(dataset_id).exists() else None,
    )


# ── GET /datasets ──────────────────────────────────────────────

@router.get(
    "/datasets",
    response_model=DatasetListResponse,
    summary="List semua dataset",
)
async def list_datasets():
    """Kembalikan ringkasan semua dataset yang tersimpan di disk."""
    from app.core.config import settings

    summaries = []
    for meta_file in settings.META_DIR.glob("*_meta.json"):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                m = json.load(f)
            summaries.append(DatasetSummary(
                dataset_id   = m["dataset_id"],
                filename     = m["filename"],
                status       = m["status"],
                created_at   = datetime.fromisoformat(m["created_at"]),
                processed_at = (
                    datetime.fromisoformat(m["processed_at"])
                    if m.get("processed_at") else None
                ),
            ))
        except Exception:
            continue

    summaries.sort(key=lambda x: x.created_at, reverse=True)
    return DatasetListResponse(total=len(summaries), datasets=summaries)


# ── DELETE /dataset/{dataset_id} ───────────────────────────────

@router.delete("/dataset/{dataset_id}", summary="Hapus dataset dari disk")
async def delete_dataset(dataset_id: str):
    """
    Hapus semua data dataset dari disk: direktori upload, mapping, meta.

    **Catatan:** Tidak menghapus data dari Neo4j dan tidak menghapus vector/fulltext index.
    """
    load_meta(dataset_id)  # validasi: pastikan dataset ada

    removed: list[str] = []
    for target in [upload_dir(dataset_id), mapping_path(dataset_id), meta_path(dataset_id)]:
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            removed.append(str(target))

    print(f"\n🗑️  Deleted | dataset={dataset_id} | removed={removed}\n")

    return {
        "dataset_id": dataset_id,
        "deleted":    True,
        "removed":    removed,
        "message":    "Dataset dihapus dari disk. Neo4j dan vector index tidak terpengaruh.",
    }