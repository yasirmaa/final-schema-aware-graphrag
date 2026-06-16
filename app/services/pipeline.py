"""
app/services/pipeline.py
Step-step pipeline ingest: normalize → mapping → graph → embed.
Dipanggil dari routes.py — tidak ada FastAPI dependency di sini.
"""

from __future__ import annotations

import json
from typing import Any
from fastapi import HTTPException

from app.core.config import settings
from app.models.schemas import (
    EmbedStatus,
    GraphBuildStatus,
    MappingStatus,
    NormalizeStatus,
)
from app.utils.neo4j_utils import (
    count_neo4j,
    load_mapping,
    mapping_path,
    upload_dir,
)


# ═══════════════════════════════════════════════════════════════
# STEP 1 — NORMALIZE (Disesuaikan tanpa _meta)
# ═══════════════════════════════════════════════════════════════

def step_normalize(
    dataset_id: str,
    json_data:  Any,
) -> tuple[NormalizeStatus, dict | list, dict]:
    """
    Normalize JSON + extract schema via genson.

    Returns:
        (normalize_status, normalized_data, schemas)
    """
    from app.normalizer import process as normalize_and_schema

    normalized_data, schemas = normalize_and_schema(
        json_data,
        save_dir=upload_dir(dataset_id),
    )
    
    # Hitung metrik secara dinamis berdasarkan bentuk data baru
    list_count = 0
    total_records = 0
    lists_info = {}

    if isinstance(normalized_data, list):
        # Plain List
        list_count = 1
        total_records = len(normalized_data)
        lists_info = {"root_list": total_records}
        
    elif isinstance(normalized_data, dict):
        # Cek apakah Multi-Entity (semua value adalah list)
        is_multi = len(normalized_data) > 0 and all(isinstance(v, list) for v in normalized_data.values())
        
        if is_multi:
            list_count = len(normalized_data)
            for key, records in normalized_data.items():
                lists_info[key] = len(records)
                total_records += len(records)
        else:
            # Single Object Dict
            list_count = 1
            total_records = 1
            lists_info = {"single_object": 1}

    status = NormalizeStatus(
        status        = "success",
        list_count    = list_count,
        total_records = total_records,
        lists         = lists_info,
        warnings      = [], # Warnings dihapus karena prinsip lossless
        message       = f"{list_count} entitas, total {total_records} records.",
    )

    print(f"✅ Normalize | {list_count} entities | dataset={dataset_id}")
    return status, normalized_data, schemas


# ═══════════════════════════════════════════════════════════════
# STEP 2 — MAPPING (Tetap sama)
# ═══════════════════════════════════════════════════════════════

def step_mapping(
    dataset_id: str,
    schemas:    dict,
    override:   dict | None,
) -> tuple[MappingStatus, dict]:
    """Generate atau load mapping. Prioritas: override → cached → LLM."""
    from app.mapping_generator import (
        generate_graph_mapping,
        is_multi_mapping,
        validate_mapping,
    )

    token_usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    if override:
        mapping     = override
        warnings    = validate_mapping(mapping)
        source      = "override"

    elif mapping_path(dataset_id).exists():
        mapping     = load_mapping(dataset_id)
        warnings    = []
        source      = "cached"

    else:
        try:
            mapping, token_usage = generate_graph_mapping(
                schemas,
                api_key=settings.OPENAI_API_KEY,
            )
            source = token_usage.get("source", "llm")

        except RuntimeError as e:
            # Error dari try-catch di generate_graph_mapping (model not found, auth, dll)
            err_msg = str(e)
            print(f"❌ Mapping  | LLM error: {err_msg} | dataset={dataset_id}")
            raise HTTPException(
                status_code=500,
                detail=f"LLM mapping gagal: {err_msg}"
            )

        except Exception as e:
            # Fallback untuk error tak terduga
            err_msg = f"{type(e).__name__}: {e}"
            print(f"❌ Mapping  | Unexpected error: {err_msg} | dataset={dataset_id}")
            raise HTTPException(
                status_code=500,
                detail=f"LLM mapping error tak terduga: {err_msg}"
            )

        warnings = validate_mapping(mapping)

        source   = "llm"

    with open(mapping_path(dataset_id), "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    mode       = "multi-entity" if is_multi_mapping(mapping) else "single-entity"
    map_tokens = token_usage.get("total_tokens", 0)

    if is_multi_mapping(mapping):
        status = MappingStatus(
            status          = "success",
            source          = "override" if override else "llm",
            mode            = mode,
            entities        = [e["main_node"]["label"] for e in mapping.get("entities", [])],
            cross_relations = len(mapping.get("cross_relations", [])),
            warnings        = warnings,
            message         = f"Mapping [{mode}] dari sumber: {source}.",
            mapping_tokens  = map_tokens,
        )
    else:
        status = MappingStatus(
            status         = "success",
            source         = "override" if override else "llm",
            mode           = mode,
            main_node      = mapping.get("main_node", {}).get("label"),
            related_nodes  = len(mapping.get("related_nodes", [])),
            warnings       = warnings,
            message        = f"Mapping [{mode}] dari sumber: {source}.",
            mapping_tokens = map_tokens,
        )

    print(f"✅ Mapping  | {mode} | source={source} | tokens={map_tokens} | dataset={dataset_id}")
    for w in warnings:
        print(f"   ⚠️  {w}")

    return status, mapping


# ═══════════════════════════════════════════════════════════════
# STEP 3 — BUILD GRAPH (Ganti parameter normalized_root)
# ═══════════════════════════════════════════════════════════════

def step_build_graph(
    dataset_id:      str,
    normalized_data: dict | list,
    mapping:         dict,
    rebuild:         bool,
) -> GraphBuildStatus:
    """Build Knowledge Graph di Neo4j."""
    if not rebuild:
        print(f"⏭️  KG       | skipped | dataset={dataset_id}")
        return GraphBuildStatus(
            status  = "skipped",
            rebuilt = False,
            message = "Build graph dilewati (rebuild_graph=false).",
        )

    try:
        from app.graph_builder import GraphBuilder

        builder = GraphBuilder(
            settings.NEO4J_URI,
            settings.NEO4J_USER,
            settings.NEO4J_PASSWORD,
        )
        builder.build(normalized_data, mapping, clear_first=True)
        builder.close()

        nodes, rels = count_neo4j()
        print(f"✅ KG       | {nodes} nodes | {rels} rels | dataset={dataset_id}")
        return GraphBuildStatus(
            status              = "success",
            rebuilt             = True,
            total_nodes         = nodes,
            total_relationships = rels,
            message             = f"Graph: {nodes} nodes, {rels} relationships.",
        )

    except Exception as exc:
        print(f"❌ KG       | {exc}")
        return GraphBuildStatus(
            status  = "failed",
            rebuilt = False,
            message = f"Build graph gagal: {exc}",
        )


# ═══════════════════════════════════════════════════════════════
# STEP 4 — EMBED & RESOLVE (Tetap sama)
# ═══════════════════════════════════════════════════════════════

def step_embed(
    dataset_id:   str,
    mapping:      dict,
    graph_status: GraphBuildStatus,
    build:        bool,
    meta:         dict,
) -> tuple[EmbedStatus, str | None, str | None, str | None]:
    
    vec_index_name: str | None = meta.get("vec_index_name")
    ft_index_name:  str | None = meta.get("ft_index_name")
    node_label:     str | None = meta.get("node_label")

    if not build:
        print(f"⏭️  Embed    | skipped | vec={vec_index_name} | ft={ft_index_name} | dataset={dataset_id}")
        return (
            EmbedStatus(
                status         = "skipped",
                node_label     = node_label     or "",
                vec_index_name = vec_index_name or "",
                ft_index_name  = ft_index_name  or "",
                message        = (
                    f"Embedding dilewati. "
                    f"Index aktif: vec='{vec_index_name or 'tidak ada'}', "
                    f"ft='{ft_index_name or 'tidak ada'}'."
                ),
            ),
            vec_index_name, ft_index_name, node_label,
        )

    if graph_status.status == "failed":
        print(f"⏭️  Embed    | skipped (graph failed) | dataset={dataset_id}")
        return (
            EmbedStatus(
                status  = "skipped",
                message = "Embedding dilewati karena build graph gagal.",
            ),
            vec_index_name, ft_index_name, node_label,
        )

    try:
        from app.embedder import VectorIndexer

        indexer = VectorIndexer(
            settings.NEO4J_URI,
            settings.NEO4J_USER,
            settings.NEO4J_PASSWORD,
            api_key=settings.OPENAI_API_KEY,
        )
        vec_idx, ft_idx, lbl, total_embedded, emb_tokens = indexer.build_for_mapping(mapping)
        indexer.close()

        vec_index_name = vec_idx
        ft_index_name  = ft_idx or None
        node_label     = lbl

        print(
            f"✅ Embed    | {total_embedded} nodes | "
            f"vec={vec_idx} | ft={ft_idx or 'N/A'} | "
            f"tokens={emb_tokens} | dataset={dataset_id}"
        )
        return (
            EmbedStatus(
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
            ),
            vec_index_name, ft_index_name, node_label,
        )

    except Exception as exc:
        print(f"❌ Embed    | {exc}")
        return (
            EmbedStatus(status="failed", message=f"Build embedding gagal: {exc}"),
            vec_index_name, ft_index_name, node_label,
        )

def resolve_overall_status(
    normalize_status: NormalizeStatus,
    mapping_status:   MappingStatus,
    graph_status:     GraphBuildStatus,
    embed_status:     EmbedStatus,
) -> tuple[str, str]:
    norm_ok    = normalize_status.status == "success"
    mapping_ok = mapping_status.status   == "success"
    graph_ok   = graph_status.status     in ("success", "skipped")
    embed_ok   = embed_status.status     in ("success", "skipped")

    if norm_ok and mapping_ok and graph_ok and embed_ok:
        return "success", "Pipeline selesai. Dataset siap di-query via POST /query."
    if norm_ok and mapping_ok and graph_ok:
        return "partial", "Graph berhasil, tapi embedding gagal. Vector/fulltext search tidak tersedia."
    if norm_ok and mapping_ok:
        return "partial", "Mapping berhasil, tapi build graph gagal. Cek koneksi Neo4j."
    return "failed", "Pipeline gagal di tahap normalize atau mapping. Cek detail error."