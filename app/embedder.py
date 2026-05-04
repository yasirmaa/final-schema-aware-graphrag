"""
app/embedder.py
Vector Indexer — menambahkan embedding ke node Neo4j yang sudah dibangun GraphBuilder.

Alur build:
  1. CREATE VECTOR INDEX IF NOT EXISTS di Neo4j (HNSW, cosine, 1536 dim)
  2. MATCH semua node main_label
  3. Build teks representatif per node dari string/array properties
  4. Batch embed via OpenAI text-embedding-3-small
  5. Simpan dengan db.create.setNodeVectorProperty() — BUKAN SET biasa

Catatan:
  - Hanya main_node yang di-embed (bukan related_nodes seperti Currency, Language)
  - index_name format: vec_{node_label.lower()}
  - Untuk multi-entity mapping, embed entity pertama (main entity)
  - Backward compatible: jika index sudah ada, IF NOT EXISTS skip create
"""

import os
from neo4j import GraphDatabase
from openai import OpenAI

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

EMBED_MODEL      = "text-embedding-3-small"
EMBED_DIMENSIONS = 1536


# ─────────────────────────────────────────────────────────────
# STANDALONE UTILITY
# ─────────────────────────────────────────────────────────────

def embed_query(text: str, api_key: str | None = None) -> list[float]:
    """
    Embed satu string query. Lightweight — tidak butuh koneksi Neo4j.
    Dipakai di routes.py sebelum NL2Cypher dipanggil.
    """
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    resp   = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def resolve_main_cfg(mapping: dict) -> dict:
    """
    Ambil main_node config dari mapping (single atau multi-entity).
    Untuk multi-entity, ambil entity pertama.
    """
    if "entities" in mapping:
        return mapping["entities"][0]["main_node"]
    return mapping["main_node"]


def index_name_from_mapping(mapping: dict) -> str:
    """Hitung index_name dari mapping. Format: vec_{label.lower()}"""
    main_cfg   = resolve_main_cfg(mapping)
    node_label = main_cfg["label"]
    return f"vec_{node_label.lower()}"


# ─────────────────────────────────────────────────────────────
# VECTOR INDEXER
# ─────────────────────────────────────────────────────────────

class VectorIndexer:
    """
    Menambahkan vector embedding ke node Neo4j yang sudah ada,
    lalu membuat/memperbarui HNSW vector index di atasnya.

    Kompatibel dengan Neo4j 5.11+ (menggunakan db.index.vector.queryNodes)
    dan 2025.x/2026.x (index otomatis pakai provider vector-3.0).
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
    ) -> tuple[str, str, int]:
        """
        Build embeddings untuk semua main_node dari mapping.

        Return: (index_name, node_label, total_embedded)
        """
        main_cfg   = resolve_main_cfg(mapping)
        node_label = main_cfg["label"]
        idx_name   = f"vec_{node_label.lower()}"

        print(f"🧠 VectorIndexer: (:{node_label}) → index '{idx_name}'")

        self._create_vector_index(node_label, idx_name)
        total = self._embed_and_store(node_label, main_cfg, idx_name, batch_size)

        return idx_name, node_label, total

    # ── Step A: Buat vector index ─────────────────────────────

    def _create_vector_index(self, node_label: str, index_name: str) -> None:
        """
        Buat vector index HNSW dengan IF NOT EXISTS.
        Neo4j 2025.09+ otomatis pakai provider vector-3.0.
        """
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
            s.run(cypher) # type: ignore
        print(f"  ✅ Vector index '{index_name}' siap (:{node_label})")

    # ── Step B: Build teks per node ───────────────────────────

    def _build_text(self, node_props: dict, main_cfg: dict) -> str:
        """
        Gabungkan semua string/array property menjadi satu teks semantik.
        Format: "NilaiIdentifier | prop2: val | prop3: a, b, c"

        Strategi:
        - Identifier selalu di depan (paling penting)
        - String props: "propName: value"
        - Array props:  "propName: val1, val2"
        - Number/bool props: dilewati (tidak berguna untuk semantic search)
        """
        id_prop = main_cfg.get("identifier_property", "name")
        parts   = []

        # Identifier selalu pertama
        id_val = node_props.get(id_prop)
        if id_val is not None:
            parts.append(str(id_val))

        for p in main_cfg.get("properties", []):
            prop_name = p["property_name"]
            prop_type = p.get("type", "string")

            if prop_name == id_prop:
                continue   # sudah ditambahkan

            val = node_props.get(prop_name)
            if val is None:
                continue

            if prop_type in ("string", "text") and isinstance(val, str) and val.strip():
                parts.append(f"{prop_name}: {val}")

            elif prop_type in ("array", "list") and isinstance(val, list):
                items = [str(v) for v in val if v is not None and str(v).strip()]
                if items:
                    parts.append(f"{prop_name}: {', '.join(items)}")

        return " | ".join(parts) if parts else "unknown"

    # ── Step C: Embed batch ───────────────────────────────────

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding via OpenAI API."""
        resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
        return [item.embedding for item in resp.data]

    # ── Step D: Embed + simpan ke Neo4j ──────────────────────

    def _embed_and_store(
        self,
        node_label:  str,
        main_cfg:    dict,
        index_name:  str,
        batch_size:  int,
    ) -> int:
        """
        Baca semua node, embed per batch, simpan embedding ke Neo4j.
        Menggunakan db.create.setNodeVectorProperty() — wajib, bukan SET.
        """
        id_prop = main_cfg.get("identifier_property", "name")

        # Ambil semua node
        with self.driver.session() as s:
            result = s.run(f"MATCH (n:{node_label}) RETURN n") # type: ignore
            nodes  = [dict(r["n"]) for r in result]

        if not nodes:
            print(f"  ⚠️  Tidak ada node (:{node_label}) ditemukan, skip embedding.")
            return 0

        print(f"  📋 {len(nodes)} node akan di-embed (batch_size={batch_size})...")
        total_stored = 0

        for i in range(0, len(nodes), batch_size):
            batch = nodes[i: i + batch_size]
            texts = [self._build_text(n, main_cfg) for n in batch]

            try:
                embeddings = self._embed_batch(texts)
            except Exception as e:
                print(f"  ⚠️  Batch {i // batch_size + 1} embed gagal: {e}")
                continue

            with self.driver.session() as s:
                for node_props, embedding in zip(batch, embeddings):
                    # Tentukan property untuk MATCH — id_prop atau _mergeKey sebagai fallback
                    node_id = node_props.get(id_prop)
                    if node_id is not None:
                        match_prop  = id_prop
                        match_value = node_id
                    else:
                        merge_key = node_props.get("_mergeKey")
                        if merge_key is None:
                            continue   # tidak bisa di-match, skip
                        match_prop  = "_mergeKey"
                        match_value = merge_key

                    try:
                        s.run(
                            f"MATCH (n:{node_label} {{{match_prop}: $val}}) "
                            f"CALL db.create.setNodeVectorProperty(n, 'embedding', $emb)", # type: ignore
                            val=match_value,
                            emb=embedding,
                        )
                    except Exception as e:
                        print(f"  ⚠️  Gagal simpan embedding node {match_value}: {e}")

            total_stored += len(batch)
            print(f"    ↳ {total_stored}/{len(nodes)} embedded")

        print(f"  ✅ Embedding selesai: {total_stored} node → index '{index_name}'")
        return total_stored

    # ── Utility ───────────────────────────────────────────────

    def index_exists(self, index_name: str) -> bool:
        """Cek apakah vector index sudah ada di Neo4j."""
        with self.driver.session() as s:
            result = s.run(
                "SHOW VECTOR INDEXES YIELD name "
                "WHERE name = $name RETURN count(*) AS c",
                name=index_name,
            )
            return result.single()["c"] > 0  # type: ignore[index]

    def drop_index(self, index_name: str) -> None:
        """Hapus vector index (untuk testing / rebuild)."""
        with self.driver.session() as s:
            s.run(f"DROP INDEX `{index_name}` IF EXISTS") # type: ignore
        print(f"  🗑️  Index '{index_name}' dihapus.")