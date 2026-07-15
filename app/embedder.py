"""
app/embedder.py
Vector + Fulltext Indexer untuk Neo4j Schema-Aware RAG.

Alur build (/process):
  1. Ekstrak SELURUH konfigurasi node dari mapping (Main, Related, Child).
  2. Iterasi per label node:
     a. CREATE VECTOR INDEX IF NOT EXISTS (HNSW cosine)
     b. CREATE FULLTEXT INDEX IF NOT EXISTS (BM25, string props dari mapping)
     c. Build teks gabungan per node dari properti
     d. Batch embed via OpenAI
     e. Simpan via db.create.setNodeVectorProperty() dengan elementId()
"""

from __future__ import annotations

import os
from neo4j import GraphDatabase
from openai import OpenAI
from app.core.config import settings


# ─────────────────────────────────────────────────────────────
# STANDALONE UTILITIES
# ─────────────────────────────────────────────────────────────

def embed_query(text: str, api_key: str | None = None) -> tuple[list[float], int]:
    """Embed satu string query. Lightweight — tidak butuh koneksi Neo4j."""
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    resp   = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=[text])
    return resp.data[0].embedding, resp.usage.total_tokens


def extract_all_node_configs(mapping: dict) -> list[dict]:
    """
    Schema-Aware: Mengekstrak SELURUH node config dari mapping 
    (termasuk main_node, related_nodes, dan child_nodes terdalam).
    """
    configs = []

    def _traverse(node_list):
        for node in node_list:
            configs.append(node)
            if node.get("child_nodes"):
                _traverse(node["child_nodes"])

    if "entities" in mapping:
        for entity in mapping["entities"]:
            if "main_node" in entity:
                configs.append(entity["main_node"])
            if "related_nodes" in entity:
                _traverse(entity["related_nodes"])
    else:
        if "main_node" in mapping:
            configs.append(mapping["main_node"])
        if "related_nodes" in mapping:
            _traverse(mapping["related_nodes"])

    return configs


# ─────────────────────────────────────────────────────────────
# VECTOR INDEXER
# ─────────────────────────────────────────────────────────────

class VectorIndexer:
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
        Build vector & fulltext index + embeddings untuk SEMUA node di mapping.
        """
        node_configs = extract_all_node_configs(mapping)
        
        all_vec_indices = []
        all_ft_indices  = []
        all_labels      = []
        grand_total_embedded = 0
        grand_total_tokens   = 0

        for cfg in node_configs:
            node_label   = cfg["label"]
            vec_idx_name = f"vec_{node_label.lower()}"
            ft_idx_name  = f"ft_{node_label.lower()}"
            
            all_labels.append(node_label)
            all_vec_indices.append(vec_idx_name)

            print(f"\n🧠 VectorIndexer: Menginisiasi Label (:{node_label})")
            
            # Step A: Vector index
            self.drop_index(vec_idx_name)
            self._create_vector_index(node_label, vec_idx_name)

            # Step B: Fulltext index
            string_props = self._get_string_properties(cfg)
            if string_props:
                self._create_fulltext_index(node_label, ft_idx_name, string_props)
                all_ft_indices.append(ft_idx_name)
            else:
                print("  ⚠️  Tidak ada string property, fulltext index dilewati.")

            # Step C: Embed + simpan
            embedded, tokens = self._embed_and_store(node_label, cfg, batch_size)
            
            grand_total_embedded += embedded
            grand_total_tokens   += tokens

        # Menggabungkan nama-nama index menjadi comma-separated string agar sesuai dengan skema Pydantic
        final_vec_idx = ", ".join(all_vec_indices)
        final_ft_idx  = ", ".join(all_ft_indices) if all_ft_indices else ""
        final_labels  = ", ".join(all_labels)

        return final_vec_idx, final_ft_idx, final_labels, grand_total_embedded, grand_total_tokens

    # ── Step A & B (Index Creation) ───────────────────────────

    def _create_vector_index(self, node_label: str, index_name: str) -> None:
        cypher = f"""
            CREATE VECTOR INDEX `{index_name}` IF NOT EXISTS
            FOR (n:{node_label}) ON (n.embedding)
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {settings.EMBEDDING_DIMENSIONS},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
        """
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            s.run(cypher)  # type: ignore
        print(f"  ✅ Vector index '{index_name}' siap.")

    def _get_string_properties(self, cfg: dict) -> list[str]:
        """Ambil properti bertipe string untuk keperluan Fulltext / BM25."""
        result: list[str] = []
        id_prop = cfg.get("identifier_property", "")
        if id_prop:
            result.append(id_prop)
        for p in cfg.get("properties", []):
            name = p["property_name"]
            if p.get("type", "string") in ("string", "text") and name != id_prop:
                result.append(name)
        return result

    def _create_fulltext_index(self, node_label: str, index_name: str, string_props: list[str]) -> None:
        props_str = ", ".join(f"n.{p}" for p in string_props)
        cypher    = f"""
            CREATE FULLTEXT INDEX `{index_name}` IF NOT EXISTS
            FOR (n:{node_label})
            ON EACH [{props_str}]
        """
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            s.run(cypher)  # type: ignore
        print(f"  ✅ Fulltext index '{index_name}' siap.")

    # ── Step C (Embedding & Storage) ──────────────────────────

    def _build_text(self, node_props: dict, cfg: dict) -> str:
        """Menggabungkan seluruh properti node menjadi satu teks semantik."""
        id_prop = cfg.get("identifier_property", "")
        parts: list[str] = []

        if id_prop and id_prop in node_props:
            parts.append(f"{id_prop}: {node_props[id_prop]}")

        for p in cfg.get("properties", []):
            name = p["property_name"]
            ptype = p.get("type", "string")
            if name == id_prop:
                continue
            val = node_props.get(name)
            if val is None:
                continue
            if ptype in ("string", "text") and isinstance(val, str) and val.strip():
                parts.append(f"{name}: {val}")
            elif ptype in ("integer", "number", "boolean"):
                parts.append(f"{name}: {val}")
            elif ptype in ("array", "list") and isinstance(val, list):
                items = [str(v) for v in val if v is not None and str(v).strip()]
                if items:
                    parts.append(f"{name}: {', '.join(items)}")

        return " | ".join(parts) if parts else "unknown entity"

    def _embed_batch(self, texts: list[str]) -> tuple[list[list[float]], int]:
        resp        = self.client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
        sorted_data = sorted(resp.data, key=lambda e: e.index)
        return [item.embedding for item in sorted_data], resp.usage.total_tokens

    def _embed_and_store(self, node_label: str, cfg: dict, batch_size: int) -> tuple[int, int]:
        """
        Menggunakan elementId(n) dengan UNWIND untuk update batch secara masif.
        """
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            # Ambil elementId internal dan propertinya
            result = s.run(f"MATCH (n:{node_label}) RETURN elementId(n) AS eid, n")  # type: ignore
            nodes  = [{"eid": r["eid"], "props": dict(r["n"])} for r in result]

        if not nodes:
            print(f"  ⚠️  Tidak ada data pada node (:{node_label}), dilewati.")
            return 0, 0

        print(f"  📋 Mulai embedding {len(nodes)} node (:{node_label})...")
        total_stored = 0
        total_tokens = 0

        for i in range(0, len(nodes), batch_size):
            batch = nodes[i: i + batch_size]
            texts = [self._build_text(item["props"], cfg) for item in batch]

            try:
                # 1. API Call ke OpenAI sudah di-batch (Cepat)
                embeddings, batch_tokens = self._embed_batch(texts)
            except Exception as e:
                print(f"  ⚠️  Batch gagal di OpenAI: {e}")
                continue

            total_tokens += batch_tokens

            # 2. Siapkan payload data untuk dikirim ke Neo4j sekaligus
            batch_data = [
                {"eid": item["eid"], "emb": emb} 
                for item, emb in zip(batch, embeddings)
            ]

            # 3. Gunakan UNWIND untuk memproses semua update dalam 1 Query (SANGAT CEPAT)
            cypher = f"""
                UNWIND $batch_data AS row
                MATCH (n:{node_label}) WHERE elementId(n) = row.eid
                CALL db.create.setNodeVectorProperty(n, 'embedding', row.emb)
            """
            
            try:
                with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                    s.run(cypher, batch_data=batch_data) # type: ignore
                total_stored += len(batch)
            except Exception as e:
                print(f"  ⚠️  Gagal simpan batch ke Neo4j: {e}")

        print(f"  ✅ Tersimpan: {total_stored} node | tokens: {total_tokens}")
        return total_stored, total_tokens

    # ── Utilities ─────────────────────────────────────────────
    def drop_index(self, index_name: str) -> None:
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            s.run(f"DROP INDEX `{index_name}` IF EXISTS")  # type: ignore
        print(f"  🗑️  Index '{index_name}' dihapus.")