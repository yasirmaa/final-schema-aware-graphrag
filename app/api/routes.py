"""
app/api/routes.py
Graph RAG — Schema-Aware Adaptive Retrieval.

Endpoints:
    POST   /upload               — Upload JSON dataset → dataset_id
    POST   /process/{dataset_id} — Normalize + mapping + graph + embed + fulltext
    POST   /query                — NL query via NL2Cypher + Adaptive Retrieval
    GET    /dataset/{dataset_id} — Info + mapping dataset
    GET    /datasets             — List semua dataset
    DELETE /dataset/{dataset_id} — Hapus dari disk

PERUBAHAN (semua ISU diselesaikan):
  ISU 1  — generate_graph_mapping() di-unpack sebagai (mapping, token_usage)
  ISU 2  — Hapus duplicate imports dalam body upload_dataset
  ISU 3  — Semua endpoint pakai QueryResponse (bukan QueryResponseV2)
  ISU 4  — _run_kg_query capture embedding_tokens dari engine.token_history
  ISU 10 — build_for_mapping() di-unpack 5-tuple:
            (vec_idx, ft_idx, label, total, tokens)

TOKEN TRACKING (semua dari response.usage — ground truth API):
  /process → MappingStatus.mapping_tokens     (LLM generate mapping)
           → EmbedStatus.embedding_tokens     (embed semua nodes)
  /query   → TokenUsage.embedding_tokens      (embed satu query)
           → TokenUsage.prompt_tokens         (Σ LLM prompt semua steps)
           → TokenUsage.completion_tokens     (Σ LLM completion)
           → TokenUsage.total_tokens          = semua di atas
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import settings
from app.models.schemas import (
    DatasetInfo,
    DatasetListResponse,
    DatasetSummary,
    EmbedStatus,
    GraphBuildStatus,
    MappingStatus,
    NormalizeStatus,
    ProcessRequest,
    ProcessResponse,
    QueryRequest,
    QueryResponse,
    TokenUsage,
    UploadResponse,
)

router = APIRouter()


# ═══════════════════════════════════════════════════════════════
# PATH HELPERS
# ═══════════════════════════════════════════════════════════════

def _upload_dir(dataset_id: str):
    return settings.UPLOAD_DIR / dataset_id


def _mapping_path(dataset_id: str):
    return settings.MAPPINGS_DIR / f"{dataset_id}_mapping.json"


def _meta_path(dataset_id: str):
    return settings.META_DIR / f"{dataset_id}_meta.json"


# ═══════════════════════════════════════════════════════════════
# DISK I/O HELPERS
# ═══════════════════════════════════════════════════════════════

def _save_meta(dataset_id: str, meta: dict) -> None:
    with open(_meta_path(dataset_id), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)


def _load_meta(dataset_id: str) -> dict:
    path = _meta_path(dataset_id)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' tidak ditemukan. Upload terlebih dahulu.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_mapping(dataset_id: str) -> dict:
    path = _mapping_path(dataset_id)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Mapping untuk dataset '{dataset_id}' belum ada. "
                "Jalankan POST /process/{dataset_id} terlebih dahulu."
            ),
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_json_file(dataset_id: str) -> Any:
    upload_dir = _upload_dir(dataset_id)
    if not upload_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Direktori upload untuk dataset '{dataset_id}' tidak ditemukan.",
        )
    json_files = list(upload_dir.glob("*.json"))
    if not json_files:
        raise HTTPException(
            status_code=404,
            detail=f"Tidak ada file JSON di direktori dataset '{dataset_id}'.",
        )
    with open(json_files[0], "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════
# PIPELINE HELPERS
# ═══════════════════════════════════════════════════════════════

def _count_neo4j() -> tuple[int, int]:
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
        )
        with driver.session() as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]  # type: ignore
            rels  = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]  # type: ignore
        driver.close()
        return int(nodes), int(rels)
    except Exception:
        return 0, 0


def _build_schema_str(mapping: dict) -> str:
    """Konversi mapping (single atau multi-entity) ke teks schema."""
    from app.nl2cypher         import build_graph_schema_str
    from app.mapping_generator import is_multi_mapping

    lines = [f"Dataset: {mapping.get('context', '')}"]

    if is_multi_mapping(mapping):
        for entity in mapping.get("entities", []):
            mn = entity["main_node"]
            lines.append(f"\nNode: (:{mn['label']})")
            lines.append(f"  Identifier: {mn['identifier_property']}")
            lines.append("  Properties:")
            for p in mn.get("properties", []):
                lines.append(f"    - {p['property_name']} ({p['type']})")
            for rn in entity.get("related_nodes", []):
                lines.append(f"\nNode: (:{rn['label']})")
                lines.append(f"  Relasi dari {mn['label']}: [:{rn['relation']}]")
                for p in rn.get("properties", []):
                    lines.append(f"    - {p['property_name']} ({p['type']})")

        lines.append("\nCross-Relations:")
        for cr in mapping.get("cross_relations", []):
            lines.append(
                f"  (:{cr['from_label']})-[:{cr['relation']}]->(:{cr['to_label']})"
                f"  match: {cr['from_field']} = {cr['match_property']}"
            )
    else:
        lines.append(build_graph_schema_str(mapping))

    return "\n".join(lines)


def _run_kg_query(
    mapping:        dict,
    query:          str,
    vec_index_name: str | None = None,
    ft_index_name:  str | None = None,
    node_label:     str | None = None,
) -> tuple[str, str, dict, list, str]:
    """
    Jalankan NL query ke Neo4j via NL2CypherEngine.

    Engine dengan adaptive retrieval:
      - Embed query jika vec_index_name tersedia (token di-track)
      - LLM pilih strategi: structural / vector / fulltext / hybrid
      - Execute + synthesize

    Returns:
        (answer, cypher_str, token_dict, contexts, search_mode)

        token_dict = {
          "prompt_tokens":     int,  — Σ LLM (ground truth)
          "completion_tokens": int,
          "embedding_tokens":  int,  — embed query (ground truth)   ← ISU 4
          "total_tokens":      int,
        }
    """
    from app.nl2cypher import NL2CypherEngine

    engine = NL2CypherEngine(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USER,
        neo4j_password=settings.NEO4J_PASSWORD,
        mapping=mapping,
        api_key=settings.OPENAI_API_KEY,
        vec_index_name=vec_index_name,
        ft_index_name=ft_index_name,
        node_label=node_label,
    )
    engine.schema_str = _build_schema_str(mapping)

    try:
        buf = StringIO()
        with redirect_stdout(buf):
            result = engine.query(query)
        verbose_log = buf.getvalue().strip()
        if verbose_log:
            print(verbose_log)
    finally:
        engine.close()

    if isinstance(result, dict):
        answer      = result.get("answer", "")
        cypher      = result.get("cypher_query", "")
        tokens      = result.get("tokens", {
            "prompt_tokens": 0, "completion_tokens": 0,
            "embedding_tokens": 0, "total_tokens": 0,
        })
        contexts    = result.get("contexts", [])
        search_mode = result.get("search_mode", "structural")
    else:
        answer      = str(result) if result else "(no answer)"
        cypher      = ""
        tokens      = {
            "prompt_tokens": 0, "completion_tokens": 0,
            "embedding_tokens": 0, "total_tokens": 0,
        }
        contexts    = []
        search_mode = "structural"

    return answer.strip(), cypher, tokens, contexts, search_mode


# ═══════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════

# ── POST /upload ───────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse, summary="Upload JSON dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload file JSON. Mendukung JSON array biasa dan NDJSON (satu objek per baris).
    File dinormalisasi ke JSON array sebelum disimpan.
    """
    # ISU 2: semua import sudah di top-level, tidak ada duplikat di sini
    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Hanya file .json yang diterima.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="File yang diupload kosong.")

    # Coba parse JSON biasa dulu
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # Fallback: NDJSON (satu objek per baris)
        try:
            lines  = content.decode("utf-8").splitlines()
            parsed = [json.loads(line) for line in lines if line.strip()]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"JSON tidak valid: {exc}")

    # Normalisasi ke list
    if not isinstance(parsed, list):
        parsed = [parsed]

    for i, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise HTTPException(status_code=422, detail=f"Item ke-{i} bukan object JSON")

    normalized_content = json.dumps(parsed).encode("utf-8")

    dataset_id  = uuid.uuid4().hex[:12]
    dataset_dir = _upload_dir(dataset_id)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    file_path = dataset_dir / file.filename  # type: ignore[arg-type]
    with open(file_path, "wb") as f:
        f.write(normalized_content)

    _save_meta(dataset_id, {
        "dataset_id":      dataset_id,
        "filename":        file.filename,
        "file_size":       len(normalized_content),
        "status":          "uploaded",
        "created_at":      datetime.now().isoformat(),
        "processed_at":    None,
        "normalize":       {"converted_from_ndjson": not content.startswith(b"[")},
        "mapping_mode":    "",
        "vec_index_name":  None,
        "ft_index_name":   None,
        "node_label":      None,
    })

    print(f"\n✅ Uploaded: {file.filename} | dataset_id={dataset_id} | {len(normalized_content)} bytes\n")

    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename,  # type: ignore[arg-type]
        file_size=len(normalized_content),
        status="uploaded",
        message="File berhasil diupload. Jalankan POST /process/{dataset_id}.",
    )


# ── POST /process/{dataset_id} ─────────────────────────────────

@router.post(
    "/process/{dataset_id}",
    response_model=ProcessResponse,
    summary="Normalize + mapping + graph + vector/fulltext index",
)
async def process_dataset(dataset_id: str, req: ProcessRequest = ProcessRequest()):  # type: ignore
    """
    Full pipeline:
      1. Normalize — JSON → flat lists
      2. Extract schema — skema per list
      3. Generate mapping — via LLM (token di-track)
      4. Build Knowledge Graph — di Neo4j
      5. Build indexes — vector (HNSW) + fulltext (BM25) + embed nodes

    build_vectors=false → skip step 5 (pakai index yang sudah ada).
    rebuild_graph=false → skip step 4 (reuse graph yang ada).
    """
    meta    = _load_meta(dataset_id)
    t_start = time.time()

    # ── Step 1+2: Normalize + Schema ──────────────────────────
    normalize_status: NormalizeStatus

    try:
        from app.normalizer import process as normalize_and_schema

        json_data                = _load_json_file(dataset_id)
        normalized_root, schemas = normalize_and_schema(
            json_data, save_dir=_upload_dir(dataset_id)
        )
        pipeline_meta = normalized_root.get("_meta", {})
        data_keys     = [k for k in normalized_root if k != "_meta"]

        normalize_status = NormalizeStatus(
            status        = "success",
            list_count    = len(data_keys),
            total_records = pipeline_meta.get("total_records", 0),
            lists         = {k: len(normalized_root[k]) for k in data_keys},
            warnings      = pipeline_meta.get("warnings", []),
            message       = f"{len(data_keys)} list, {pipeline_meta.get('total_records', 0)} records.",
        )
        print(f"✅ Normalize | {len(data_keys)} lists | dataset={dataset_id}")

    except HTTPException:
        raise
    except Exception as exc:
        meta["status"] = "failed"
        _save_meta(dataset_id, meta)
        raise HTTPException(status_code=500, detail=f"Normalisasi gagal: {exc}")

    # ── Step 3: Mapping ────────────────────────────────────────
    mapping_status: MappingStatus
    mapping_token_usage: dict = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "model": "", "source": "",
    }

    try:
        from app.mapping_generator import (
            generate_graph_mapping,
            is_multi_mapping,
            validate_mapping,
        )

        if req.mapping_override:
            mapping              = req.mapping_override
            warnings             = validate_mapping(mapping)
            source               = "override"
            mapping_token_usage["source"] = "override"

        elif _mapping_path(dataset_id).exists():
            mapping              = _load_mapping(dataset_id)
            warnings             = []
            source               = "cached"
            mapping_token_usage["source"] = "cached"

        else:
            # ISU 1: unpack (mapping, token_usage) — bukan hanya mapping
            mapping, mapping_token_usage = generate_graph_mapping(
                schemas, api_key=settings.OPENAI_API_KEY
            )
            warnings = validate_mapping(mapping)
            source   = "llm"

        with open(_mapping_path(dataset_id), "w") as f:
            json.dump(mapping, f, indent=2)

        mode = "multi-entity" if is_multi_mapping(mapping) else "single-entity"
        map_tokens = mapping_token_usage.get("total_tokens", 0)

        if is_multi_mapping(mapping):
            mapping_status = MappingStatus(
                status          = "success",
                source          = source,
                mode            = mode,
                entities        = [e["main_node"]["label"] for e in mapping.get("entities", [])],
                cross_relations = len(mapping.get("cross_relations", [])),
                warnings        = warnings,
                message         = f"Mapping [{mode}] dari sumber: {source}.",
                mapping_tokens  = map_tokens,
            )
        else:
            mapping_status = MappingStatus(
                status        = "success",
                source        = source,
                mode          = mode,
                main_node     = mapping.get("main_node", {}).get("label"),
                related_nodes = len(mapping.get("related_nodes", [])),
                warnings      = warnings,
                message       = f"Mapping [{mode}] dari sumber: {source}.",
                mapping_tokens = map_tokens,
            )

        print(f"✅ Mapping  | {mode} | source={source} | tokens={map_tokens} | dataset={dataset_id}")
        for w in warnings:
            print(f"  ⚠️  {w}")

    except HTTPException:
        raise
    except Exception as exc:
        meta["status"] = "failed"
        _save_meta(dataset_id, meta)
        raise HTTPException(status_code=500, detail=f"Pembuatan mapping gagal: {exc}")

    # ── Step 4: Build Graph ────────────────────────────────────
    graph_status: GraphBuildStatus

    if req.rebuild_graph:
        try:
            from app.graph_builder import GraphBuilder

            builder = GraphBuilder(
                settings.NEO4J_URI, settings.NEO4J_USER, settings.NEO4J_PASSWORD
            )
            builder.build(normalized_root, mapping, clear_first=True)
            builder.close()

            nodes, rels = _count_neo4j()
            graph_status = GraphBuildStatus(
                status              = "success",
                rebuilt             = True,
                total_nodes         = nodes,
                total_relationships = rels,
                message             = f"Graph: {nodes} nodes, {rels} relationships.",
            )
            print(f"✅ KG       | {nodes} nodes | {rels} rels | dataset={dataset_id}")

        except Exception as exc:
            graph_status = GraphBuildStatus(
                status  = "failed",
                rebuilt = False,
                message = f"Build graph gagal: {exc}",
            )
            print(f"❌ KG       | {exc}")
    else:
        graph_status = GraphBuildStatus(
            status  = "skipped",
            rebuilt = False,
            message = "Build graph dilewati (rebuild_graph=false).",
        )
        print(f"⏭️  KG       | skipped | dataset={dataset_id}")

    # ── Step 5: Build Vector + Fulltext Index + Embed ─────────
    embed_status: EmbedStatus

    # Ambil nilai lama dari meta sebagai fallback jika skip
    vec_index_name: str | None = meta.get("vec_index_name")
    ft_index_name:  str | None = meta.get("ft_index_name")
    node_label:     str | None = meta.get("node_label")

    if req.build_vectors and graph_status.status in ("success", "skipped"):
        try:
            from app.embedder import VectorIndexer

            indexer = VectorIndexer(
                settings.NEO4J_URI,
                settings.NEO4J_USER,
                settings.NEO4J_PASSWORD,
                api_key=settings.OPENAI_API_KEY,
            )
            # ISU 10: unpack 5-tuple (vec_idx, ft_idx, label, total, tokens)
            vec_idx, ft_idx, lbl, total_embedded, emb_tokens = indexer.build_for_mapping(mapping)
            indexer.close()

            vec_index_name = vec_idx
            ft_index_name  = ft_idx or None   # simpan None jika tidak ada string prop
            node_label     = lbl

            embed_status = EmbedStatus(
                status           = "success",
                node_label       = lbl,
                vec_index_name   = vec_idx,
                ft_index_name    = ft_idx,
                total_embedded   = total_embedded,
                embedding_tokens = emb_tokens,
                message          = (
                    f"{total_embedded} node (:{lbl}) di-embed. "
                    f"Vector: '{vec_idx}', Fulltext: '{ft_idx or 'N/A'}'."
                ),
            )
            print(
                f"✅ Embed    | {total_embedded} nodes | "
                f"vec={vec_idx} | ft={ft_idx or 'N/A'} | "
                f"tokens={emb_tokens} | dataset={dataset_id}"
            )

        except Exception as exc:
            embed_status = EmbedStatus(
                status  = "failed",
                message = f"Build embedding gagal: {exc}",
            )
            print(f"❌ Embed    | {exc}")

    elif req.build_vectors and graph_status.status == "failed":
        embed_status = EmbedStatus(
            status  = "skipped",
            message = "Embedding dilewati karena build graph gagal.",
        )
        print(f"⏭️  Embed    | skipped (graph failed) | dataset={dataset_id}")

    else:
        # build_vectors=False — tampilkan info index yang sudah ada
        embed_status = EmbedStatus(
            status         = "skipped",
            node_label     = node_label or "",
            vec_index_name = vec_index_name or "",
            ft_index_name  = ft_index_name  or "",
            message        = (
                f"Embedding dilewati. "
                f"Index aktif: vec='{vec_index_name or 'tidak ada'}', "
                f"ft='{ft_index_name or 'tidak ada'}'."
            ),
        )
        print(f"⏭️  Embed    | skipped | vec={vec_index_name} | ft={ft_index_name} | dataset={dataset_id}")

    # ── Overall status ─────────────────────────────────────────
    graph_ok   = graph_status.status in ("success", "skipped")
    mapping_ok = mapping_status.status == "success"
    embed_ok   = embed_status.status   in ("success", "skipped")

    if mapping_ok and graph_ok and embed_ok:
        overall = "success"
        msg     = "Pipeline selesai. Siap di-query via POST /query."
    elif mapping_ok and graph_ok:
        overall = "partial"
        msg     = "Graph berhasil, tapi embedding gagal. Vector/fulltext search tidak tersedia."
    elif mapping_ok:
        overall = "partial"
        msg     = "Mapping berhasil, tapi build graph gagal. Cek Neo4j."
    else:
        overall = "failed"
        msg     = "Pipeline gagal. Cek error di normalize/mapping."

    # ── Update meta ────────────────────────────────────────────
    elapsed = round(time.time() - t_start, 2)
    meta.update({
        "status":         "processed" if overall != "failed" else "failed",
        "processed_at":   datetime.now().isoformat(),
        "normalize": {
            "list_count":    normalize_status.list_count,
            "total_records": normalize_status.total_records,
        },
        "mapping_mode":   mapping_status.mode,
        "mapping_tokens": map_tokens,
        # Search index info — dipakai saat query
        "vec_index_name": vec_index_name,
        "ft_index_name":  ft_index_name,
        "node_label":     node_label,
    })
    _save_meta(dataset_id, meta)

    return ProcessResponse(
        dataset_id     = dataset_id,
        normalize      = normalize_status,
        mapping        = mapping_status,
        graph          = graph_status,
        embed          = embed_status,
        overall_status = overall,
        elapsed_sec    = elapsed,
        message        = msg,
    )


# ── POST /query ────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,  # ISU 3: unified, bukan QueryResponseV2
    summary="Natural language query — adaptive retrieval",
)
async def query_dataset(req: QueryRequest):
    """
    Jalankan pertanyaan NL terhadap Knowledge Graph.

    Engine memilih strategi retrieval otomatis berdasarkan pertanyaan + schema:
      - structural  : pure Cypher (agregasi, filter, relasi)
      - vector      : semantic similarity
      - fulltext    : keyword BM25
      - hybrid      : UNION vector + fulltext + RRF manual

    Token breakdown di response:
      tokens.embedding_tokens  — embed query (ground truth API)
      tokens.prompt_tokens     — Σ LLM prompt semua steps
      tokens.completion_tokens — Σ LLM completion
      tokens.total_tokens      — semua di atas
    """
    meta = _load_meta(req.dataset_id)
    if meta.get("status") != "processed":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Dataset belum diproses (status='{meta.get('status')}'). "
                "Jalankan POST /process/{dataset_id} terlebih dahulu."
            ),
        )

    t_start = time.time()

    try:
        mapping = _load_mapping(req.dataset_id)

        # Ambil search config dari meta
        vec_index_name: str | None = meta.get("vec_index_name")
        ft_index_name:  str | None = meta.get("ft_index_name")
        node_label:     str | None = meta.get("node_label")

        # ISU 4: tokens sekarang include embedding_tokens
        answer, cypher, tokens, contexts, search_mode = _run_kg_query(
            mapping        = mapping,
            query          = req.query,
            vec_index_name = vec_index_name,
            ft_index_name  = ft_index_name,
            node_label     = node_label,
        )
        elapsed_ms = round((time.time() - t_start) * 1000, 2)

        print(f"\n{'='*60}")
        print(f"QUERY       : {req.query}")
        print(f"MODE        : {search_mode}")
        print(f"VEC INDEX   : {vec_index_name or 'N/A'}")
        print(f"FT INDEX    : {ft_index_name  or 'N/A'}")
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
                prompt_tokens     = tokens.get("prompt_tokens", 0),
                completion_tokens = tokens.get("completion_tokens", 0),
                embedding_tokens  = tokens.get("embedding_tokens", 0),
                total_tokens      = tokens.get("total_tokens", 0),
                model             = "gpt-4o-mini",
            ),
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
    """Ambil metadata, info normalisasi, mapping, dan index info."""
    meta    = _load_meta(dataset_id)
    mapping = None
    if _mapping_path(dataset_id).exists():
        mapping = _load_mapping(dataset_id)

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
            "list_count":     meta.get("normalize", {}).get("list_count",    0),
            "total_records":  meta.get("normalize", {}).get("total_records", 0),
            "mapping_mode":   meta.get("mapping_mode",   ""),
            "mapping_tokens": meta.get("mapping_tokens", 0),
            # Search index info
            "vec_index_name": meta.get("vec_index_name"),
            "ft_index_name":  meta.get("ft_index_name"),
            "node_label":     meta.get("node_label"),
        },
        mapping = mapping,
    )


# ── GET /datasets ──────────────────────────────────────────────

@router.get(
    "/datasets",
    response_model=DatasetListResponse,
    summary="List semua dataset",
)
async def list_datasets():
    """Kembalikan ringkasan semua dataset yang tersimpan di disk."""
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
    Hapus semua data dataset dari disk: upload, mapping, meta.
    TIDAK menghapus data dari Neo4j dan TIDAK menghapus vector/fulltext index.
    """
    _load_meta(dataset_id)
    removed: list[str] = []

    upload_dir = _upload_dir(dataset_id)
    if upload_dir.exists():
        shutil.rmtree(upload_dir)
        removed.append(str(upload_dir))

    mapping_file = _mapping_path(dataset_id)
    if mapping_file.exists():
        mapping_file.unlink()
        removed.append(str(mapping_file))

    meta_file = _meta_path(dataset_id)
    if meta_file.exists():
        meta_file.unlink()
        removed.append(str(meta_file))

    print(f"\n🗑️  Deleted dataset: {dataset_id} | removed: {removed}\n")

    return {
        "dataset_id": dataset_id,
        "deleted":    True,
        "removed":    removed,
        "message":    "Dataset dihapus dari disk. Neo4j dan vector index tidak terpengaruh.",
    }