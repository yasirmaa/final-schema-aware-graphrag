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
# SCHEMA STRING
# ═══════════════════════════════════════════════════════════════

def build_schema_str(mapping: dict) -> str:
    """Konversi mapping (single atau multi-entity) ke teks schema untuk NL2Cypher."""
    from app.mapping_generator import is_multi_mapping
    from app.nl2cypher         import build_graph_schema_str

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


# ═══════════════════════════════════════════════════════════════
# KG QUERY RUNNER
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
    """
    Jalankan NL query ke Neo4j via NL2CypherEngine.

    Returns:
        (answer, cypher_str, token_dict, contexts, search_mode)

        token_dict keys:
            prompt_tokens, completion_tokens, embedding_tokens, total_tokens
    """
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