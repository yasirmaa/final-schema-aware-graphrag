"""
app/services/query_service.py
Logic untuk NL query: schema string builder + NL2Cypher engine runner.
Dipanggil dari routes.py — tidak ada FastAPI dependency di sini.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO

from app.core.config import settings


# ═══════════════════════════════════════════════════════════════
# SCHEMA STRING (Disederhanakan untuk Menghindari Duplikasi Kode)
# ═══════════════════════════════════════════════════════════════

def build_schema_str(mapping: dict) -> str:
    """
    Menggunakan fungsi terpusat dari nl2cypher untuk membangun 
    skema teks terpadu (Lossless & Bersih dari Noise).
    """
    from app.nl2cypher import build_graph_schema_str
    return build_graph_schema_str(mapping)


# ═══════════════════════════════════════════════════════════════
# ... Bagian KG QUERY RUNNER & _EMPTY_TOKENS Tetap Sama ...
# ═══════════════════════════════════════════════════════════════

_EMPTY_TOKENS: dict = {
    "prompt_tokens":     0,
    "completion_tokens": 0,
    "embedding_tokens":  0,
    "total_tokens":      0,
}


def run_kg_query(
    mapping:        dict,
    query:          str,
    vec_index_name: str | None = None,
    ft_index_name:  str | None = None,
    node_label:     str | None = None,
) -> tuple[str, str, dict, list, str]:
    """Jalankan NL query ke Neo4j via NL2CypherEngine."""
    from app.nl2cypher import NL2CypherEngine

    engine = NL2CypherEngine(
        neo4j_uri      = settings.NEO4J_URI,
        neo4j_user     = settings.NEO4J_USER,
        neo4j_password = settings.NEO4J_PASSWORD,
        mapping        = mapping,
        api_key        = settings.OPENAI_API_KEY,
        vec_index_name = vec_index_name,
        ft_index_name  = ft_index_name,
        node_label     = node_label,
    )
    engine.schema_str = build_schema_str(mapping)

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
        return (
            result.get("answer", "").strip(),
            result.get("cypher_query", ""),
            result.get("tokens", _EMPTY_TOKENS),
            result.get("contexts", []),
            result.get("search_mode", "structural"),
        )

    return str(result) if result else "(no answer)", "", _EMPTY_TOKENS, [], "structural"