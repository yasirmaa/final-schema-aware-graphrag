"""
app/embedder.py
Vector + Fulltext Indexer untuk Neo4j Schema-Aware RAG.

PERUBAHAN:
  ISU 8  — EMBED_MODEL / EMBED_DIMENSIONS sebagai satu-satunya sumber kebenaran.
            nl2cypher.py mengimport dari sini (tidak duplikat lagi).
  ISU 9  — _embed_batch() return (vectors, tokens)
  ISU 10 — build_for_mapping() return (vec_idx, ft_idx, label, total, tokens) 5-tuple
  ISU 11 — embed_query() standalone return (vector, tokens)
  ISU 12 — _create_fulltext_index() schema-aware (hanya string properties dari mapping)

Alur build (/process):
  1. CREATE VECTOR INDEX IF NOT EXISTS  (HNSW cosine)
  2. CREATE FULLTEXT INDEX IF NOT EXISTS (BM25, string props dari mapping)
  3. Build teks per node dari mapping
  4. Batch embed via OpenAI
  5. Simpan via db.create.setNodeVectorProperty()
"""

from __future__ import annotations

import os
from neo4j import GraphDatabase
from openai import OpenAI


# ─────────────────────────────────────────────────────────────
# CANONICAL EMBEDDING CONSTANTS — SATU-SATUNYA SUMBER
# nl2cypher.py mengimport dari sini:
#   from app.embedder import EMBED_MODEL, EMBED_DIMENSIONS
# ─────────────────────────────────────────────────────────────

EMBED_MODEL      = "text-embedding-3-large"
EMBED_DIMENSIONS = 3072   # ganti ke 1536 jika pakai text-embedding-3-small


# ─────────────────────────────────────────────────────────────
# STANDALONE UTILITIES
# ─────────────────────────────────────────────────────────────

def embed_query(text: str, api_key: str | None = None) -> tuple[list[float], int]:
    """
    Embed satu string query. Lightweight — tidak butuh koneksi Neo4j.

    Returns:
        (vector, tokens)
        tokens dari response.usage.total_tokens (ground truth API)
    """
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    resp   = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding, resp.usage.total_tokens


def resolve_main_cfg(mapping: dict) -> dict:
    """Ambil main_node config dari mapping. Multi-entity → entity pertama."""
    if "entities" in mapping:
        return mapping["entities"][0]["main_node"]
    return mapping["main_node"]


def index_name_from_mapping(mapping: dict) -> str:
    """Vector index name. Format: vec_{label.lower()}"""
    return f"vec_{resolve_main_cfg(mapping)['label'].lower()}"


def ft_index_name_from_mapping(mapping: dict) -> str:
    """Fulltext index name. Format: ft_{label.lower()}"""
    return f"ft_{resolve_main_cfg(mapping)['label'].lower()}"


# ─────────────────────────────────────────────────────────────
# VECTOR INDEXER
# ─────────────────────────────────────────────────────────────

class VectorIndexer:
    """
    Menambahkan vector embedding + fulltext index ke node Neo4j.

    Kompatibel dengan:
      Neo4j 5.11+    — vector-1.0 provider
      Neo4j 5.18+    — vector-2.0 provider
      Neo4j 2025.09+ — vector-3.0 (default, otomatis dipilih)
    """

    def __init__(self, uri: str, user: str, password: str, api_key: str | None = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def close(self):
        self.driver.close()

    # ── Entry point ───────────────────────────────────────────

    def build_for_mapping(
        self,
        mapping:    dict,
        batch_size: int = 100,
    ) -> tuple[str, str, str, int, int]:
        """
        Build vector index + fulltext index + embeddings untuk semua main_node.

        Returns:
            (vec_index_name, ft_index_name, node_label, total_embedded, total_tokens)

            vec_index_name  — nama vector index (untuk semantic query)
            ft_index_name   — nama fulltext index (kosong jika tidak ada string prop)
            node_label      — label Neo4j yang diindex
            total_embedded  — jumlah node berhasil di-embed
            total_tokens    — total embedding API tokens (ground truth)
        """
        main_cfg     = resolve_main_cfg(mapping)
        node_label   = main_cfg["label"]
        vec_idx_name = f"vec_{node_label.lower()}"
        ft_idx_name  = f"ft_{node_label.lower()}"

        print(f"🧠 VectorIndexer: (:{node_label})")
        print(f"   Vector index  : {vec_idx_name}")
        print(f"   Fulltext index: {ft_idx_name}")

        # Step A: Vector index
        self._create_vector_index(node_label, vec_idx_name)

        # Step B: Fulltext index (schema-aware)
        string_props = self._get_string_properties(main_cfg)
        if string_props:
            self._create_fulltext_index(node_label, ft_idx_name, string_props)
        else:
            print("  ⚠️  Tidak ada string property, fulltext index dilewati.")
            ft_idx_name = ""

        # Step C: Embed + simpan
        total_embedded, total_tokens = self._embed_and_store(
            node_label, main_cfg, vec_idx_name, batch_size
        )

        return vec_idx_name, ft_idx_name, node_label, total_embedded, total_tokens

    # ── Step A ────────────────────────────────────────────────

    def _create_vector_index(self, node_label: str, index_name: str) -> None:
        cypher = f"""
            CREATE VECTOR INDEX `{index_name}` IF NOT EXISTS
            FOR (n:{node_label}) ON (n.embedding)
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {EMBED_DIMENSIONS},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
        """
        with self.driver.session() as s:
            s.run(cypher)  # type: ignore
        print(f"  ✅ Vector index '{index_name}' siap (dim={EMBED_DIMENSIONS})")

    # ── Step B ────────────────────────────────────────────────

    def _get_string_properties(self, main_cfg: dict) -> list[str]:
        """Schema-aware: hanya string-type properties untuk BM25."""
        result: list[str] = []
        id_prop = main_cfg.get("identifier_property", "")
        if id_prop:
            result.append(id_prop)
        for p in main_cfg.get("properties", []):
            name = p["property_name"]
            if p.get("type", "string") in ("string", "text") and name != id_prop:
                result.append(name)
        return result

    def _create_fulltext_index(
        self,
        node_label:   str,
        index_name:   str,
        string_props: list[str],
    ) -> None:
        props_str = ", ".join(f"n.{p}" for p in string_props)
        cypher    = f"""
            CREATE FULLTEXT INDEX `{index_name}` IF NOT EXISTS
            FOR (n:{node_label})
            ON EACH [{props_str}]
        """
        with self.driver.session() as s:
            s.run(cypher)  # type: ignore
        print(f"  ✅ Fulltext index '{index_name}' siap — props: {string_props}")

    # ── Step C ────────────────────────────────────────────────

    def _build_text(self, node_props: dict, main_cfg: dict) -> str:
        """Konversi node properties → teks semantik."""
        id_prop = main_cfg.get("identifier_property", "name")
        parts: list[str] = []

        id_val = node_props.get(id_prop)
        if id_val is not None:
            parts.append(str(id_val))

        for p in main_cfg.get("properties", []):
            name = p["property_name"]
            ptype = p.get("type", "string")
            if name == id_prop:
                continue
            val = node_props.get(name)
            if val is None:
                continue
            if ptype in ("string", "text") and isinstance(val, str) and val.strip():
                parts.append(f"{name}: {val}")
            elif ptype in ("array", "list") and isinstance(val, list):
                items = [str(v) for v in val if v is not None and str(v).strip()]
                if items:
                    parts.append(f"{name}: {', '.join(items)}")

        return " | ".join(parts) if parts else "unknown"

    def _embed_batch(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """
        Batch embedding via OpenAI API.
        Returns (vectors, tokens) — tokens ground truth dari response.usage.
        """
        resp        = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
        sorted_data = sorted(resp.data, key=lambda e: e.index)
        return [item.embedding for item in sorted_data], resp.usage.total_tokens

    def _embed_and_store(
        self,
        node_label:  str,
        main_cfg:    dict,
        index_name:  str,
        batch_size:  int,
    ) -> tuple[int, int]:
        """
        Embed semua node + simpan ke Neo4j via setNodeVectorProperty.
        Returns (total_stored, total_tokens).
        """
        id_prop = main_cfg.get("identifier_property", "name")

        with self.driver.session() as s:
            result = s.run(f"MATCH (n:{node_label}) RETURN n")  # type: ignore
            nodes  = [dict(r["n"]) for r in result]

        if not nodes:
            print(f"  ⚠️  Tidak ada node (:{node_label}), skip.")
            return 0, 0

        print(f"  📋 {len(nodes)} node akan di-embed (batch_size={batch_size})...")
        total_stored = 0
        total_tokens = 0

        for i in range(0, len(nodes), batch_size):
            batch = nodes[i: i + batch_size]
            texts = [self._build_text(n, main_cfg) for n in batch]

            try:
                embeddings, batch_tokens = self._embed_batch(texts)
            except Exception as e:
                print(f"  ⚠️  Batch {i // batch_size + 1} gagal: {e}")
                continue

            total_tokens += batch_tokens

            with self.driver.session() as s:
                for node_props, emb in zip(batch, embeddings):
                    node_id = node_props.get(id_prop)
                    if node_id is not None:
                        match_prop, match_value = id_prop, node_id
                    else:
                        mk = node_props.get("_mergeKey")
                        if mk is None:
                            continue
                        match_prop, match_value = "_mergeKey", mk
                    try:
                        s.run(
                            f"MATCH (n:{node_label} {{{match_prop}: $val}}) "
                            f"CALL db.create.setNodeVectorProperty(n, 'embedding', $emb)",  # type: ignore
                            val=match_value, emb=emb,
                        )
                    except Exception as e:
                        print(f"  ⚠️  Gagal simpan embedding {match_value}: {e}")

            total_stored += len(batch)
            print(f"    ↳ {total_stored}/{len(nodes)} | tokens batch: {batch_tokens}")

        print(f"  ✅ Selesai: {total_stored} node | total tokens: {total_tokens}")
        return total_stored, total_tokens

    # ── Utilities ─────────────────────────────────────────────

    def index_exists(self, index_name: str) -> bool:
        with self.driver.session() as s:
            r = s.run(
                "SHOW VECTOR INDEXES YIELD name WHERE name = $n RETURN count(*) AS c",
                n=index_name,
            )
            return r.single()["c"] > 0  # type: ignore

    def drop_index(self, index_name: str) -> None:
        with self.driver.session() as s:
            s.run(f"DROP INDEX `{index_name}` IF EXISTS")  # type: ignore
        print(f"  🗑️  Index '{index_name}' dihapus.")