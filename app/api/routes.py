"""
app/api/routes.py
Graph RAG — FastAPI route definitions.

Pola mengikuti Hybrid RAG:
  - File upload disimpan ke disk  (UPLOAD_DIR / dataset_id / filename)
  - Mapping disimpan ke disk      (MAPPINGS_DIR / dataset_id_mapping.json)
  - Meta/status disimpan ke disk  (META_DIR / dataset_id_meta.json)

Endpoints:
    POST   /upload                  — Upload JSON dataset → dataset_id
    POST   /process/{dataset_id}    — Normalize + mapping + build graph + embed
    POST   /query                   — Natural language query via NL2Cypher + vector
    GET    /dataset/{dataset_id}    — Info + mapping dataset
    GET    /datasets                — List semua dataset
    DELETE /dataset/{dataset_id}    — Hapus dataset dari disk

[v2] Perubahan:
  - process_dataset: tambah Step 5.5 — build vector embeddings setelah graph
  - Meta menyimpan index_name + node_label untuk dipakai saat query
  - _run_kg_query: terima index_name + node_label, pass ke NL2CypherEngine
  - query_dataset: load index_name/node_label dari meta, pass ke engine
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
    QueryResponseV2,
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
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        with driver.session() as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]  # type: ignore
            rels  = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]  # type: ignore
        driver.close()
        return int(nodes), int(rels)
    except Exception:
        return 0, 0


def _build_schema_str(mapping: dict) -> str:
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
    mapping:    dict,
    query:      str,
    index_name: str | None = None,
    node_label: str | None = None,
) -> tuple[str, str, dict, list, bool]:
    """
    Jalankan NL query ke Neo4j melalui NL2CypherEngine.

    Jika index_name dan node_label tersedia, engine akan:
    - Embed query sebelum generate Cypher
    - Inject $query_embedding + $index_name sebagai Cypher params
    - LLM memutuskan sendiri apakah pakai vector search atau Cypher biasa

    Return: (answer_str, cypher_str, token_dict, contexts_list, vector_enabled)
    """
    from app.nl2cypher import NL2CypherEngine

    engine = NL2CypherEngine(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USER,
        neo4j_password=settings.NEO4J_PASSWORD,
        mapping=mapping,
        api_key=settings.OPENAI_API_KEY,
        # Vector search — None jika index belum dibangun
        index_name=index_name,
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
        answer         = result.get("answer", "")
        cypher         = result.get("cypher_query", "")
        tokens         = result.get("tokens", {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        })
        contexts       = result.get("contexts", [])
        vector_enabled = result.get("vector_enabled", False)
    else:
        answer         = str(result) if result else "(no answer)"
        cypher         = ""
        tokens         = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        contexts       = []
        vector_enabled = False

    return answer.strip(), cypher, tokens, contexts, vector_enabled


# ═══════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════

# ── POST /upload ───────────────────────────────────────────────

import json
from fastapi import HTTPException, UploadFile, File
from datetime import datetime
import uuid

@router.post("/upload", response_model=UploadResponse, summary="Upload JSON dataset")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Hanya file .json yang diterima.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="File yang diupload kosong.")

    # 🔥 STEP 1: Coba parse sebagai JSON biasa
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # 🔥 STEP 2: Fallback ke NDJSON
        try:
            lines = content.decode("utf-8").splitlines()
            parsed = [json.loads(line) for line in lines if line.strip()]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"JSON tidak valid: {exc}")

    # 🔥 VALIDASI: pastikan array of object
    if not isinstance(parsed, list):
        parsed = [parsed]

    # (optional) validasi isi object
    for i, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise HTTPException(status_code=422, detail=f"Item ke-{i} bukan object JSON")

    # 🔥 STEP 3: Convert kembali ke JSON array (normalized)
    normalized_content = json.dumps(parsed).encode("utf-8")

    # 🔥 STEP 4: Simpan
    dataset_id  = uuid.uuid4().hex[:12]
    dataset_dir = _upload_dir(dataset_id)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    file_path = dataset_dir / file.filename
    with open(file_path, "wb") as f:
        f.write(normalized_content)

    _save_meta(dataset_id, {
        "dataset_id":   dataset_id,
        "filename":     file.filename,
        "file_size":    len(normalized_content),
        "status":       "uploaded",
        "created_at":   datetime.now().isoformat(),
        "processed_at": None,
        "normalize":    {
            "converted_from_ndjson": True
        },
        "mapping_mode": "",
        "index_name":   None,
        "node_label":   None,
    })

    print(f"\n✅ Uploaded & Normalized: {file.filename} | dataset_id={dataset_id}\n")

    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename,
        file_size=len(normalized_content),
        status="uploaded",
        message="File berhasil diupload & dinormalisasi ke JSON array.",
    )


# ── POST /process/{dataset_id} ─────────────────────────────────

@router.post(
    "/process/{dataset_id}",
    response_model=ProcessResponse,
    summary="Normalize + generate mapping + build graph + embed vectors",
)
async def process_dataset(dataset_id: str, req: ProcessRequest = ProcessRequest()): # type: ignore
    """
    Menjalankan full pipeline:

    1. **Normalize** — JSON mentah → flat lists
    2. **Extract schema** — skema per list
    3. **Generate mapping** — via LLM (atau pakai mapping_override)
    4. **Build Knowledge Graph** — di Neo4j (lewati jika rebuild_graph=false)
    5. **Build Vector Embeddings** — embed main_node + buat HNSW index (jika build_vectors=true)

    build_vectors=false akan skip step embedding (pakai index yang sudah ada).
    rebuild_graph=false + build_vectors=true: hanya rebuild embeddings tanpa rebuild graph.
    """
    meta    = _load_meta(dataset_id)
    t_start = time.time()

    # ── Step 1+2: Load + Normalize + Schema ───────────────────
    normalize_status: NormalizeStatus

    try:
        from app.normalizer import process as normalize_and_schema

        json_data                  = _load_json_file(dataset_id)
        normalized_root, schemas   = normalize_and_schema(json_data, save_dir=_upload_dir(dataset_id))

        pipeline_meta = normalized_root.get("_meta", {})
        data_keys     = [k for k in normalized_root if k != "_meta"]

        normalize_status = NormalizeStatus(
            status        = "success",
            list_count    = len(data_keys),
            total_records = pipeline_meta.get("total_records", 0),
            lists         = {k: len(normalized_root[k]) for k in data_keys},
            warnings      = pipeline_meta.get("warnings", []),
            message       = f"{len(data_keys)} list, {pipeline_meta.get('total_records', 0)} total records.",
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

    try:
        from app.mapping_generator import (
            generate_graph_mapping,
            is_multi_mapping,
            validate_mapping,
        )

        if req.mapping_override:
            mapping  = req.mapping_override
            warnings = validate_mapping(mapping)
            source   = "override"
        elif _mapping_path(dataset_id).exists():
            mapping  = _load_mapping(dataset_id)
            warnings = []
            source   = "cached"
        else:
            mapping  = generate_graph_mapping(schemas, api_key=settings.OPENAI_API_KEY)
            warnings = validate_mapping(mapping)
            source   = "llm"

        with open(_mapping_path(dataset_id), "w") as f:
            json.dump(mapping, f, indent=2)

        mode = "multi-entity" if is_multi_mapping(mapping) else "single-entity"

        if is_multi_mapping(mapping):
            mapping_status = MappingStatus(
                status          = "success",
                source          = source,
                mode            = mode,
                entities        = [e["main_node"]["label"] for e in mapping.get("entities", [])],
                cross_relations = len(mapping.get("cross_relations", [])),
                warnings        = warnings,
                message         = f"Mapping [{mode}] dari sumber: {source}.",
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
            )

        print(f"✅ Mapping  | {mode} | source={source} | dataset={dataset_id}")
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
                settings.NEO4J_URI,
                settings.NEO4J_USER,
                settings.NEO4J_PASSWORD,
            )
            builder.build(normalized_root, mapping, clear_first=True)
            builder.close()

            nodes, rels = _count_neo4j()
            graph_status = GraphBuildStatus(
                status              = "success",
                rebuilt             = True,
                total_nodes         = nodes,
                total_relationships = rels,
                message             = f"Graph berhasil dibangun: {nodes} nodes, {rels} relationships.",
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

    # ── Step 5.5: Build Vector Embeddings ─────────────────────
    embed_status: EmbedStatus
    index_name:   str | None = meta.get("index_name")   # pakai yg sudah ada jika skip
    node_label:   str | None = meta.get("node_label")

    if req.build_vectors and graph_status.status in ("success", "skipped"):
        try:
            from app.embedder import VectorIndexer

            indexer            = VectorIndexer(
                settings.NEO4J_URI,
                settings.NEO4J_USER,
                settings.NEO4J_PASSWORD,
                api_key=settings.OPENAI_API_KEY,
            )
            idx_name, lbl, total = indexer.build_for_mapping(mapping)
            indexer.close()

            index_name = idx_name
            node_label = lbl

            embed_status = EmbedStatus(
                status         = "success",
                node_label     = lbl,
                index_name     = idx_name,
                total_embedded = total,
                message        = f"{total} node (:{lbl}) di-embed ke index '{idx_name}'.",
            )
            print(f"✅ Embed    | {total} nodes | index={idx_name} | dataset={dataset_id}")

        except Exception as exc:
            # Jangan hard-fail — graph tetap bisa di-query tanpa vector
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
        # build_vectors=False — pakai index yang sudah ada (jika ada)
        embed_status = EmbedStatus(
            status     = "skipped",
            node_label = node_label or "",
            index_name = index_name or "",
            message    = (
                f"Embedding dilewati (build_vectors=false). "
                f"Index aktif: '{index_name or 'tidak ada'}'."
            ),
        )
        print(f"⏭️  Embed    | skipped | index={index_name} | dataset={dataset_id}")

    # ── Tentukan overall status ────────────────────────────────
    graph_ok   = graph_status.status in ("success", "skipped")
    mapping_ok = mapping_status.status == "success"
    embed_ok   = embed_status.status   in ("success", "skipped")

    if mapping_ok and graph_ok and embed_ok:
        overall = "success"
        msg     = "Pipeline selesai. Siap di-query via POST /query."
    elif mapping_ok and graph_ok:
        overall = "partial"
        msg     = "Graph berhasil, tapi embedding gagal. Vector search tidak tersedia."
    elif mapping_ok:
        overall = "partial"
        msg     = "Mapping berhasil, tapi build graph gagal. Cek Neo4j."
    else:
        overall = "failed"
        msg     = "Pipeline gagal. Cek error di normalize/mapping."

    # ── Update meta di disk ────────────────────────────────────
    elapsed = round(time.time() - t_start, 2)
    meta.update({
        "status":       "processed" if overall != "failed" else "failed",
        "processed_at": datetime.now().isoformat(),
        "normalize": {
            "list_count":    normalize_status.list_count,
            "total_records": normalize_status.total_records,
        },
        "mapping_mode": mapping_status.mode,
        # Vector search info — dipakai saat query
        "index_name":   index_name,
        "node_label":   node_label,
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

@router.post("/query", response_model=QueryResponseV2, summary="Natural language query via NL2Cypher + vector search")
async def query_dataset(req: QueryRequest):
    """
    Jalankan pertanyaan natural language terhadap Knowledge Graph.

    Jika dataset memiliki vector index (dibangun via process dengan build_vectors=true),
    engine secara otomatis akan:
    - Embed pertanyaan user
    - Memberi tahu LLM bahwa $query_embedding + $index_name tersedia sebagai Cypher param
    - LLM memilih sendiri kapan pakai vector search vs Cypher struktural

    Tidak ada perubahan di sisi request — transparant untuk client.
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

        # Ambil vector search config dari meta (None jika belum di-embed)
        index_name: str | None = meta.get("index_name")
        node_label: str | None = meta.get("node_label")

        answer, cypher, tokens, contexts, vector_enabled = _run_kg_query(
            mapping    = mapping,
            query      = req.query,
            index_name = index_name,
            node_label = node_label,
        )
        elapsed_ms = round((time.time() - t_start) * 1000, 2)

        print(f"\n{'='*60}")
        print(f"QUERY  : {req.query}")
        print(f"VECTOR : {'ON (' + index_name + ')' if vector_enabled else 'OFF'}") # type: ignore
        print(f"ANSWER : {answer[:200]}{'...' if len(answer) > 200 else ''}")
        print(f"TOKENS : {tokens['total_tokens']} (prompt={tokens['prompt_tokens']}, completion={tokens['completion_tokens']})")
        print(f"Latency: {elapsed_ms:.0f}ms")
        print(f"{'='*60}\n")

        from app.models.schemas import TokenUsage

        return QueryResponse(
            dataset_id     = req.dataset_id,
            query          = req.query,
            answer         = answer,
            cypher_query   = cypher,
            latency_ms     = elapsed_ms,
            vector_enabled = vector_enabled,
            tokens         = TokenUsage(
                prompt_tokens=tokens.get("prompt_tokens", 0),
                completion_tokens=tokens.get("completion_tokens", 0),
                total_tokens=tokens.get("total_tokens", 0),
                model="gpt-4o",
            ),
            contexts=contexts,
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
            "list_count":    meta.get("normalize", {}).get("list_count",    0),
            "total_records": meta.get("normalize", {}).get("total_records", 0),
            "mapping_mode":  meta.get("mapping_mode", ""),
            # Vector info
            "index_name":    meta.get("index_name"),
            "node_label":    meta.get("node_label"),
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
    Hapus semua data dataset dari disk: file upload, mapping, dan meta.
    Tidak menghapus data dari Neo4j dan tidak menghapus vector index.
    """
    _load_meta(dataset_id)
    removed = []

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
        "message":    "Dataset dihapus dari disk. Data Neo4j dan vector index tidak terpengaruh.",
    }