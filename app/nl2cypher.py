"""
app/nl2cypher.py
NL2Cypher Query Engine — Schema-Aware Adaptive Retrieval.

ARSITEKTUR ADAPTIVE RETRIEVAL:
  LLM memilih strategi berdasarkan pertanyaan + schema + capabilities:
    A. Pure Cypher struktural  → agregasi, filter, relasi eksplisit
    B. Vector search           → semantik / konseptual
    C. Fulltext search         → exact name / keyword BM25
    D. Hybrid UNION + RRF      → recall tinggi / query ambigu
    + Graph expansion          → traversal relasi setelah A/B/C/D

TOKEN TRACKING (semua dari response.usage — ground truth API):
  embed_query         → total_embedding_tokens (embedding API)
  generate_cyphers    → total_prompt_tokens + total_completion_tokens
  fix_cypher          → total_prompt_tokens + total_completion_tokens
  synthesize_answer   → total_prompt_tokens + total_completion_tokens
  total_tokens        = embedding + prompt + completion
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship, Path  # ← untuk serialisasi
from app.core.config import settings

# ─────────────────────────────────────────────────────────────
# PROMPT UTAMA
# ─────────────────────────────────────────────────────────────

CYPHER_SYSTEM_PROMPT = """Anda adalah ahli Neo4j Cypher Query Language.
Tugas Anda: mengkonversi pertanyaan natural language menjadi satu atau lebih Cypher query yang valid.

## Graph Schema
{graph_schema}

## Aturan Wajib Penulisan Cypher

### 1. IDENTIFIER — WAJIB gunakan property identifier dari schema
CONTOH — jika schema menunjukkan:
    Node Utama: (:Country)
    Identifier : commonName
    Maka:
    BENAR : MATCH (c:Country {{commonName: 'Indonesia'}})
    SALAH : MATCH (c:Country {{name: 'Indonesia'}})     ← 'name' tidak ada di schema
    SALAH : MATCH (c:Country {{country: 'Indonesia'}})  ← bukan identifier

### 2. RETURN — hanya property yang ADA di schema (case-sensitive)

### 3. ALIAS — SELALU beri alias pada setiap node
    BENAR : MATCH (c:Country)
    SALAH : MATCH (:Country)

### 4. PROPERTY — selalu akses via alias
    BENAR : RETURN avg(c.deaths), c.name
    SALAH : RETURN avg(deaths), name

### 5. AGREGASI
    sum(), avg(), count(), min(), max()

### 6. LIMIT — superlative: minimal 5 data
    BENAR : ORDER BY c.area ASC LIMIT 5

### 7. ORDER BY — sesuai konteks; jika tidak jelas, pakai identifier

### 8. FILTER
    BENAR : WHERE c.continent = 'Asia'
    SALAH : WHERE continent = 'Asia'


### 9. MULTI NODE — jika butuh data dari node berelasi
    MATCH (c:Country)-[:HAS_CURRENCY]->(cur:Currency)
    RETURN c.name, cur.name

### 10. JOIN NODE — via relasi, BUKAN property match
    BENAR : MATCH (c:Country)-[:HAS_INFO]->(ci:CountryInfo)
    SALAH : MATCH (c:Country) MATCH (ci:CountryInfo) WHERE ci.id = c.id

### 11. SUBQUERY — gunakan WITH
    BENAR : MATCH (ref:Country {{name: 'X'}}) WITH ref.value AS rv
            MATCH (c:Country) WHERE c.value > rv

### 12. MULTI QUERY — jika pertanyaan butuh data dari lebih dari satu entitas terpisah
    - Buat query terpisah untuk setiap entitas/data yang dibutuhkan
    - Beri label deskriptif pada setiap query agar mudah diidentifikasi
    - KHUSUSNYA untuk relasi berbasis array atau perbandingan antara dua entitas
    Contoh: "Siapa pemilik dan semua menu di Cibus?" → 2 query:
    Query 1 (label: "data_pemilik") → ambil data owner
    Query 2 (label: "data_menu")   → ambil semua menu
    
    Contoh: "Apakah A dan B berbatasan?" → 2 query:
    Query 1 (label: "batas_a") → MATCH (x:Country {commonName: 'A'}) RETURN x.commonName, x.borders
    Query 2 (label: "batas_b") → MATCH (y:Country {commonName: 'B'}) RETURN y.commonName, y.borders
    
### 13. DISAMBIGUATION — jika nilai bisa masuk ke > 1 property, buat Multi Query

### 14. OUTPUT FORMAT — HANYA JSON array
    [
      {{
        "label": "nama_deskriptif_query",
        "cypher": "MATCH ... RETURN ..."
      }}
    ]
    - Satu query → tetap array dengan satu elemen
    - label: snake_case, deskriptif
    - WAJIB KELUARKAN HANYA JSON.
    - DILARANG MEMBERIKAN TEKS PENJELASAN, PENGANTAR, ATAU KESIMPULAN.
    
### 15. APOSTROPHE / TANDA PETIK DALAM STRING VALUE
    Jika nilai property mengandung tanda petik tunggal (apostrof), contoh: "She's", "Don't", "GOP's":

    WAJIB gunakan double quote untuk string tersebut:
    BENAR : MATCH (c:Article {headline: "Candace Parker Reveals She's Married"})
    SALAH : MATCH (c:Article {headline: 'Candace Parker Reveals She\'s Married'})
    SALAH : MATCH (c:Article {headline: 'Candace Parker Reveals She's Married'})

### 16. TRANSLASI KEYWORD (BAHASA SESUAI SCHEMA)
    Jika pertanyaan menggunakan bahasa non-Inggris (misal: Bahasa Indonesia) tetapi entitas/data di schema menggunakan bahasa Inggris, WAJIB terjemahkan entitas tersebut ke bahasa yang sesuai dengan isi database sebelum dimasukkan ke dalam Cypher Query.
    CONTOH: 
    - "Italia" harus dicari sebagai "Italy"
    - "Inggris" harus dicari sebagai "United Kingdom"
    - "Jepang" harus dicari sebagai "Japan"

CATATAN ARRAY PROPERTIES:
    Jika property adalah array (borders, languages, dll):
    - JANGAN filter dengan WHERE ... IN
    - Gunakan MULTI QUERY, fetch array values terpisah

{search_capabilities_section}"""


# ─────────────────────────────────────────────────────────────
# SEARCH CAPABILITIES SECTION
# Diinjeksi ke prompt jika index tersedia.
# Mencakup 4 capabilities: A=Vector, B=Fulltext, C=Hybrid UNION+RRF, D=Graph Expansion
# ─────────────────────────────────────────────────────────────

SEARCH_CAPABILITIES_SECTION = """
### 15. NEO4J SEARCH CAPABILITIES (aktif — index tersedia)

Parameter runtime yang SELALU tersedia:
  $query_embedding : LIST<FLOAT> ({dims} dim) — embedding query, JANGAN re-embed
  $vec_index_name  : STRING — nama vector index
  $query_text      : STRING — teks pertanyaan asli

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PANDUAN MEMILIH STRATEGI:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  PURE CYPHER STRUKTURAL (aturan 1-14) — WAJIB jika:
    • Agregasi: rata-rata, total, berapa, count, sum, max, min
    • Superlative: terbesar, terkecil, tertinggi, terendah
    • Filter eksak dengan nilai yang sudah diketahui (judul, nama, tanggal)
    • Perbandingan dua entitas yang namanya eksplisit

  CAPABILITY A — Vector Search — gunakan jika:
    • Pertanyaan konseptual/semantik: "membahas", "berkaitan dengan", "tentang"
    • Tidak ada nilai eksak; butuh kemiripan makna
    • Query lintas bahasa (pertanyaan Indonesia, data Inggris)
    • "artikel tentang X", "berita yang membahas Y", "topik Z"

  CAPABILITY B — Graph Expansion — TAMBAHKAN setelah A jika:
    • Butuh data dari related nodes
    • Pertanyaan: "beserta X-nya", "dan Y terkait"

━━━━━━━━━━━━━━━━━━━━━━━━━━
CAPABILITY A — Vector Search
━━━━━━━━━━━━━━━━━━━━━━━━━━
CALL db.index.vector.queryNodes($vec_index_name, 5, $query_embedding)
YIELD node AS c, score
RETURN c.<identifier_property>, score
ORDER BY score DESC

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CAPABILITY B — Graph Expansion (tambahkan setelah A)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CALL db.index.vector.queryNodes($vec_index_name, 5, $query_embedding)
YIELD node AS c, score
OPTIONAL MATCH (c)-[:REL_TYPE]->(related:RelatedLabel)
RETURN c.<identifier_property>, collect(DISTINCT related.<prop>) AS related_data, score
ORDER BY score DESC

CATATAN:
  - Ganti <identifier_property>, REL_TYPE, RelatedLabel, <prop> dengan nilai dari schema
  - JANGAN hardcode nilai $vec_index_name — selalu pakai parameter
""".format(dims=settings.EMBEDDING_DIMENSIONS)


# ─────────────────────────────────────────────────────────────
# PROMPTS LAINNYA
# ─────────────────────────────────────────────────────────────

CYPHER_FIX_PROMPT = """Anda adalah ahli Neo4j Cypher Query Language.
Tugas Anda: memperbaiki Cypher yang error menjadi satu atau lebih Cypher query yang valid.
Cypher berikut menghasilkan error saat dijalankan di Neo4j.

Pertanyaan asal  : {question}
Label query      : {label}
Cypher bermasalah:
{cypher}

Error:
{error}

## Graph Schema
{graph_schema}

## Aturan Penting Tanda Petik
Jika nilai property mengandung apostrof (She's, Don't, GOP's, dll):
  WAJIB gunakan double quote → {{headline: "She's Example"}}
  JANGAN gunakan single quote → {{headline: 'She\\'s Example'}} ← SALAH


PERBAIKI CYPHER. JANGAN JAWAB DALAM BAHASA ALAMI, JAWAB HANYA DENGAN JSON. BOLEH 2 CYPHER JIKA PERLU, TAPI PASTIKAN SEMUA CYPHER VALID DAN SESUAI SCHEMA. JANGAN MASUKKAN PENJELASAN ATAU CATATAN LAIN DI LUAR JSON.:
OUTPUT FORMAT — HANYA JSON array
[
    {{
        "label": "nama_deskriptif_query",
        "cypher": "MATCH ... RETURN ..."
    }}
]
- WAJIB KELUARKAN HANYA JSON.
- DILARANG MEMBERIKAN TEKS PENJELASAN, PENGANTAR, ATAU KESIMPULAN.
"""

ANSWER_SYSTEM_PROMPT = """Kamu adalah asisten yang membantu menjawab pertanyaan berdasarkan data yang diberikan.

Instruksi:
1. Jawab HANYA berdasarkan konteks yang diberikan
2. Jika jawaban tidak ada dalam konteks, katakan "Saya tidak menemukan informasi tersebut dalam data"
3. Jangan mengarang informasi di luar konteks
4. Jawab secara ringkas dan langsung
5. Format angka dengan tepat"""


# ─────────────────────────────────────────────────────────────
# SCHEMA BUILDER
# ─────────────────────────────────────────────────────────────

def build_graph_schema_str(mapping: dict) -> str:
    lines: list[str] = []
    ctx = mapping.get("context", "")
    if ctx:
        lines.append(f"Dataset Context: {ctx}\n")

    # ── FUNGSI REKURSIF UNTUK NODE TURUNAN ─────────────────────
    def _print_related_nodes(nodes_list, depth=0):
        indent = " " * (depth * 3)
        for node in nodes_list:
            lines.append(f"\n{indent}Node: (:{node['label']})")
            lines.append(f"{indent}   Relasi dari {node.get('parent_label', 'Unknown')}: [:{node['relation']}]")
            
            if node.get("merge_by"):
                lines.append(f"{indent}   Identifier : {node['merge_by']}")
                
            lines.append(f"{indent}   Properties:")
            for p in node.get("properties", []):
                lines.append(f"{indent}    - {p['property_name']} ({p['type']})")
            
            if node.get("child_nodes"):
                _print_related_nodes(node["child_nodes"], depth + 1)

    # ── FUNGSI HELPER UNTUK MENCETAK SATU ENTITAS UTUH ──────────
    def _print_entity(entity_mapping: dict):
        main = entity_mapping.get("main_node")
        if not main:
            return
            
        lines.append(f"Node Utama: (:{main['label']})")
        lines.append(f"   Identifier : {main.get('identifier_property', 'N/A')}")
        lines.append("   Properties (akses via alias):")
        for p in main.get("properties", []):
            lines.append(f"    - {p['property_name']} ({p['type']})")

        if "related_nodes" in entity_mapping:
            _print_related_nodes(entity_mapping["related_nodes"], depth=0)

        if entity_mapping.get("reference_relations"):
            lines.append("\nRelasi Referensi:")
            for ref in entity_mapping["reference_relations"]:
                lines.append(f"   (:{main['label']})-[:{ref['relation']}]->(:{ref['target_label']})")

    # ── LOGIKA DETEKSI MULTI-ENTITY VS SINGLE-ENTITY ────────────
    if "entities" in mapping:
        # MODE MULTI-ENTITY
        for entity in mapping["entities"]:
            _print_entity(entity)
            lines.append("\n" + "─" * 40 + "\n")
            
        # Cetak cross_relations jika ada relasi antar entitas yang berbeda
        if mapping.get("cross_relations"):
            lines.append("Cross Relations (Relasi Antar Entity):")
            for cr in mapping["cross_relations"]:
                lines.append(
                    f"   (:{cr['from_label']})-[:{cr['relation']}]->(:{cr['to_label']}) "
                    f"ON MATCH {cr.get('match_property', 'N/A')}"
                )
    else:
        # MODE SINGLE-ENTITY
        _print_entity(mapping)

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# ENGINE
# ─────────────────────────────────────────────────────────────

class NL2CypherEngine:
    """
    Schema-Aware NL2Cypher Engine dengan Adaptive Retrieval.

    LLM memilih strategi berdasarkan pertanyaan + schema + capabilities.
    Semua token tracking dari response.usage (ground truth API).
    """

    def __init__(
        self,
        neo4j_uri:      str,
        neo4j_user:     str,
        neo4j_password: str,
        mapping:        dict,
        api_key:        str | None = None,
        max_retries:    int = 2,
        # ── Search indexes (opsional) ─────────────────────────
        vec_index_name: str | None = None,  # "vec_country"
        ft_index_name:  str | None = None,  # "ft_country" — boleh kosong
        node_label:     str | None = None,  # "Country"
    ):
        self.driver         = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.mapping        = mapping
        self.client         = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.schema_str     = build_graph_schema_str(mapping)
        self.max_retries    = max_retries

        self.vec_index_name = vec_index_name
        self.ft_index_name  = ft_index_name or ""
        self.node_label     = node_label
        self.search_enabled = vec_index_name is not None

        # Token tracking — direset di setiap query()
        self.total_prompt_tokens:     int = 0
        self.total_completion_tokens: int = 0
        self.total_embedding_tokens:  int = 0
        self.token_history: list[dict] = []

    def close(self):
        self.driver.close()

    # ── Serialisasi Neo4j types ───────────────────────────────

    def _serialize_value(self, value) -> object:
        """
        Rekursif flatten semua Neo4j graph types ke Python primitives
        agar aman untuk json.dumps().

        - Node       → dict berisi semua properties-nya
        - Relationship → dict berisi type + semua properties-nya
        - Path       → list of dicts (nodes sepanjang path)
        - list       → tiap elemen diproses rekursif
        - dict       → tiap value diproses rekursif
        - primitive  → dikembalikan apa adanya
        """
        if isinstance(value, Node):
            # dict(node) mengembalikan semua property node sebagai dict Python
            return {k: self._serialize_value(v) for k, v in dict(value).items()}
        if isinstance(value, Relationship):
            return {
                "_type": value.type,
                **{k: self._serialize_value(v) for k, v in dict(value).items()},
            }
        if isinstance(value, Path):
            return [self._serialize_value(n) for n in value.nodes]
        if isinstance(value, list):
            return [self._serialize_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        return value

    def _serialize_row(self, row: dict) -> dict:
        """Flatten semua value dalam satu record Neo4j."""
        return {k: self._serialize_value(v) for k, v in row.items()}

    def _safe_json(self, row: dict) -> str:
        """
        Serialize satu row ke JSON string.
        Jika masih ada type yang tidak bisa di-dump (edge case),
        fallback ke str() per value.
        """
        try:
            return json.dumps(row, ensure_ascii=False)
        except TypeError:
            safe = {k: str(v) for k, v in row.items()}
            return json.dumps(safe, ensure_ascii=False)

    # ── ISU 5: embed dengan token tracking ───────────────────

    def _embed_query(self, text: str) -> tuple[list[float], int]:
        """
        Embed teks query → (embedding, tokens).
        tokens dari response.usage.total_tokens (ground truth API).
        """
        resp   = self.client.embeddings.create(model=settings.EMBEDDING_MODEL, input=[text])
        tokens = resp.usage.total_tokens

        self.total_embedding_tokens += tokens
        self.token_history.append({
            "step":              "embed_query",
            "model":             settings.EMBEDDING_MODEL,
            "prompt_tokens":     0,
            "completion_tokens": 0,
            "embedding_tokens":  tokens,
            "total_tokens":      tokens,
        })

        return resp.data[0].embedding, tokens

    # ── Build system prompt ───────────────────────────────────

    def _build_system_prompt(self) -> str:
        capabilities = SEARCH_CAPABILITIES_SECTION if self.search_enabled else ""
        return (
            CYPHER_SYSTEM_PROMPT
            .replace("{graph_schema}", self.schema_str)
            .replace("{search_capabilities_section}", capabilities)
        )

    def _sanitize_cypher(self, cypher: str) -> str:
        """
        Sanitize Cypher string untuk menghindari unescaped apostrophe
        di dalam single-quoted string property value.
        Ubah: {prop: 'value with it's apostrophe'}
        Menjadi: {prop: "value with it's apostrophe"}
        """
        def replace_single_quoted(match: re.Match) -> str:
            content = match.group(1)
            if "'" in content:
                return f'"{content}"'
            return f"'{content}'"
        return re.sub(r"'([^']*)'", replace_single_quoted, cypher)

    # ── Generate Cyphers ──────────────────────────────────────

    def generate_cyphers(self, question: str) -> list[dict]:
        """LLM generate satu atau lebih Cypher (strategi dipilih LLM)."""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user",   "content": question},
        ]
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0,
            max_tokens=1000,
        )

        pt = response.usage.prompt_tokens      # type: ignore[union-attr]
        ct = response.usage.completion_tokens  # type: ignore[union-attr]
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step":              "generate_cyphers",
            "model":             "gpt-4o",
            "prompt_tokens":     pt,
            "completion_tokens": ct,
            "embedding_tokens":  0,
            "total_tokens":      response.usage.total_tokens,  # type: ignore[union-attr]
        })

        raw = (response.choices[0].message.content or "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()

        json_match = re.search(r'\[.*\]', raw, re.DOTALL)
        if json_match:
            raw = json_match.group(0)

        try:
            parsed = json.loads(raw)
            return [parsed] if isinstance(parsed, dict) else parsed
        except json.JSONDecodeError:
            print("  ⚠️  LLM tidak return JSON valid, fallback...")
            try:
                repaired = raw.replace("\\'", "'")
                parsed = json.loads(repaired)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
            except json.JSONDecodeError:
                pass
            return [{"label": "fallback_query", "cypher": raw}]

    # ── Fix / Retry ───────────────────────────────────────────

    def fix_cypher(self, question: str, item: dict, error: str) -> dict:  # type: ignore
        """Kirim Cypher error ke LLM untuk diperbaiki."""
        prompt = CYPHER_FIX_PROMPT.format(
            question=question,
            label=item["label"],
            cypher=item["cypher"],
            error=error,
            graph_schema=self.schema_str,
        )
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user",   "content": prompt},
        ]
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0,
            max_tokens=500,
        )

        pt = response.usage.prompt_tokens      # type: ignore[union-attr]
        ct = response.usage.completion_tokens  # type: ignore[union-attr]
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step":              "fix_cypher",
            "model":             "gpt-4o",
            "prompt_tokens":     pt,
            "completion_tokens": ct,
            "embedding_tokens":  0,
            "total_tokens":      response.usage.total_tokens,  # type: ignore[union-attr]
        })

        raw = (response.choices[0].message.content or "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and len(parsed) > 0:
                parsed = parsed[0]
            if isinstance(parsed, dict) and "cypher" in parsed:
                return parsed
        except json.JSONDecodeError:
            try:
                repaired = raw.replace("\\'", "'")
                parsed = json.loads(repaired)
                if isinstance(parsed, list) and len(parsed) > 0:
                    parsed = parsed[0]
                if isinstance(parsed, dict) and "cypher" in parsed:
                    return parsed
            except json.JSONDecodeError:
                pass
        return item

    # ── Execute ───────────────────────────────────────────────

    def execute_cypher(self, cypher: str, params: dict | None = None) -> list[dict]:
        """
        Eksekusi satu Cypher.
        Semua Neo4j graph types (Node, Relationship, Path) di-flatten
        ke Python primitives via _serialize_row() sebelum dikembalikan,
        sehingga aman untuk json.dumps() di tahap berikutnya.
        """
        with self.driver.session() as session:
            result = session.run(cypher, **(params or {}))  # type: ignore
            return [self._serialize_row(dict(r)) for r in result]

    def execute_all(
        self,
        question:     str,
        cypher_list:  list[dict],
        verbose:      bool = True,
        query_params: dict | None = None,
    ) -> list[dict]:
        executed: list[dict] = []
        params = query_params or {}

        for item in cypher_list:
            label  = item["label"]
            cypher = item["cypher"]

            # Guard: jangan eksekusi jika bukan Cypher valid
            cypher_stripped = cypher.strip()
            if not (
                cypher_stripped.upper().startswith("MATCH") or
                cypher_stripped.upper().startswith("CALL")  or
                cypher_stripped.upper().startswith("WITH")
            ):
                if verbose:
                    print(f"  ❌ [{label}] Bukan Cypher valid, skip eksekusi.")
                executed.append({
                    "label":   label,
                    "cypher":  cypher,
                    "results": [],
                    "error":   "Invalid Cypher: tidak dimulai dengan MATCH/CALL/WITH",
                })
                continue

            # Sanitize apostrof sebelum eksekusi pertama
            cypher = self._sanitize_cypher(cypher)

            error: str | None = None
            rows:  list[dict] = []

            for attempt in range(self.max_retries + 1):
                try:
                    rows  = self.execute_cypher(cypher, params)
                    error = None
                    break
                except Exception as e:
                    error = str(e)
                    if attempt < self.max_retries:
                        if verbose:
                            print(f"  ⚠️  [{label}] Error (attempt {attempt+1}), fix...")
                        fixed  = self.fix_cypher(question, {"label": label, "cypher": cypher}, error)
                        cypher = self._sanitize_cypher(fixed.get("cypher", cypher))
                        if verbose:
                            print(f"  🔧 Fixed: {cypher[:100]}...")
                    else:
                        rows = []
                        if verbose:
                            print(f"  ❌ [{label}] Gagal setelah {self.max_retries + 1} attempt.")

            executed.append({"label": label, "cypher": cypher, "results": rows, "error": error})

        return executed

    # ── Synthesize ────────────────────────────────────────────

    def synthesize_answer(self, question: str, executed: list[dict]) -> str:
        context = f"Pertanyaan: {question}\n\n"
        for item in executed:
            context += f"--- Query: {item['label']} ---\nCypher:\n{item['cypher']}\n"
            if item["error"]:
                context += f"Status: GAGAL — {item['error']}\n\n"
            else:
                context += (
                    f"Hasil ({len(item['results'])} baris):\n"
                    + json.dumps(item["results"], indent=2, ensure_ascii=False)
                    + "\n\n"
                )

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user",   "content": context},
        ]
        response = self.client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=800,
        )

        pt = response.usage.prompt_tokens      # type: ignore[union-attr]
        ct = response.usage.completion_tokens  # type: ignore[union-attr]
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step":              "synthesize_answer",
            "model":             settings.LLM_MODEL,
            "prompt_tokens":     pt,
            "completion_tokens": ct,
            "embedding_tokens":  0,
            "total_tokens":      response.usage.total_tokens,  # type: ignore[union-attr]
        })

        return (response.choices[0].message.content or "").strip()

    # ── Main Query ────────────────────────────────────────────

    def query(self, question: str, verbose: bool = True) -> dict:
        """
        Main query — LLM memilih strategi berdasarkan pertanyaan + schema.

        Returns:
            {
              "answer"       : str,
              "cypher_query" : str,
              "tokens": {
                "prompt_tokens":     int,   — Σ LLM prompt
                "completion_tokens": int,   — Σ LLM completion
                "embedding_tokens":  int,   — token embed query
                "total_tokens":      int,   — semua di atas
              },
              "token_history" : list[dict],
              "contexts"      : list[str],
              "search_mode"   : str,   — "structural"|"vector"|"fulltext"|"hybrid"
            }
        """
        print(f"\n{'='*60}")
        print(f"❓ {question}")
        if self.search_enabled:
            print(f"   vec: {self.vec_index_name} | ft: {self.ft_index_name or 'N/A'}")
        print(f"{'='*60}")

        # Reset counters
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_embedding_tokens  = 0
        self.token_history           = []

        # Step 1: Embed jika search enabled
        query_params: dict = {}
        if self.search_enabled:
            print("  🔢 Embedding query...")
            embedding, _ = self._embed_query(question)
            query_params = {
                "query_embedding": embedding,
                "vec_index_name":  self.vec_index_name,
                "ft_index_name":   self.ft_index_name,
                "query_text":      question,
            }

        # Step 2: Generate Cyphers
        cypher_list = self.generate_cyphers(question)
        if verbose:
            print(f"\n🔍 {len(cypher_list)} Cypher(s):")
            for i, item in enumerate(cypher_list, 1):
                print(f"  [{i}] {item['label']}: {item['cypher'][:120]}")

        # Step 3: Execute
        executed = self.execute_all(question, cypher_list, verbose=verbose, query_params=query_params)

        if verbose:
            print("\n📊 Raw Results:")
            for item in executed:
                if item["error"]:
                    print(f"  [{item['label']}] ❌ {item['error']}")
                else:
                    print(f"  [{item['label']}] {len(item['results'])} baris")
                    for r in item["results"][:3]:
                        print(f"    {r}")
                    if len(item["results"]) > 3:
                        print(f"    ... +{len(item['results'])-3}")

        # Early exit: semua gagal
        if all(item["error"] is not None for item in executed):
            msg = "❌ Semua query gagal. Tidak ada data untuk menjawab."
            print(f"\n{msg}")
            return self._build_result(msg, executed)

        # Early exit: semua kosong
        if all(
            len(item["results"]) == 0
            for item in executed if item["error"] is None
        ):
            msg = "Tidak ada data ditemukan untuk pertanyaan ini."
            print(f"\n{msg}")
            return self._build_result(msg, executed)

        # Step 4: Synthesize
        answer = self.synthesize_answer(question, executed)
        print(f"\n💬 Jawaban:\n{answer}")
        return self._build_result(answer, executed)

    # ── retrieve_contexts_only ────────────────────────────────

    def retrieve_contexts_only(self, question: str, verbose: bool = True) -> dict:
        """
        Untuk Hybrid RAG context fusion — ambil raw contexts TANPA synthesize_answer().

        LLM tetap memilih strategi Cypher (vector/fulltext/hybrid/structural)
        tapi tidak ada synthesis. Context raw dikembalikan untuk digabung
        dengan context dari sumber lain sebelum dikirim ke satu LLM.

        Returns:
            {
              "contexts"      : list[str],  — raw rows sebagai JSON string
              "cypher_query"  : str,
              "tokens"        : dict,       — embed + generate + fix (tanpa synthesize)
              "token_history" : list[dict],
              "status"        : "ok"|"empty"|"failed",
            }
        """
        print(f"\n{'='*60}")
        print(f"❓ [contexts-only] {question}")
        print(f"{'='*60}")

        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_embedding_tokens  = 0
        self.token_history           = []

        query_params: dict = {}
        if self.search_enabled:
            embedding, _ = self._embed_query(question)
            query_params = {
                "query_embedding": embedding,
                "vec_index_name":  self.vec_index_name,
                "ft_index_name":   self.ft_index_name,
                "query_text":      question,
            }

        cypher_list = self.generate_cyphers(question)
        executed    = self.execute_all(question, cypher_list, verbose=verbose, query_params=query_params)
        cypher_str  = " | ".join(item["cypher"] for item in executed)

        total = (
            self.total_prompt_tokens
            + self.total_completion_tokens
            + self.total_embedding_tokens
        )
        token_summary = {
            "prompt_tokens":     self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "embedding_tokens":  self.total_embedding_tokens,
            "total_tokens":      total,
        }

        if all(item["error"] is not None for item in executed):
            return {
                "contexts": [], "cypher_query": cypher_str,
                "tokens": token_summary, "token_history": self.token_history,
                "status": "failed",
            }

        # Rows sudah di-serialize di execute_cypher(), tinggal json.dumps
        contexts = [
            self._safe_json(row)
            for item in executed if item["error"] is None
            for row in item["results"]
        ]

        return {
            "contexts":      contexts,
            "cypher_query":  cypher_str,
            "tokens":        token_summary,
            "token_history": self.token_history,
            "status":        "ok" if contexts else "empty",
        }

    # ── Helpers ───────────────────────────────────────────────

    def _detect_search_mode(self, executed: list[dict]) -> str:
        """Deteksi strategi yang dipakai berdasarkan Cypher yang dijalankan."""
        cyphers      = " ".join(item["cypher"] for item in executed).lower()
        has_vector   = "db.index.vector.querynodes"   in cyphers
        has_fulltext = "db.index.fulltext.querynodes" in cyphers
        if has_vector and has_fulltext:
            return "hybrid"
        if has_vector:
            return "vector"
        if has_fulltext:
            return "fulltext"
        return "structural"

    def _build_result(self, answer: str, executed: list[dict]) -> dict:
        """
        Build return dict standar dengan semua token tracking.
        Rows sudah di-serialize di execute_cypher(), _safe_json()
        sebagai safety net terakhir sebelum dikembalikan.
        """
        cypher_str  = " | ".join(item["cypher"] for item in executed)
        search_mode = self._detect_search_mode(executed)

        contexts = [
            self._safe_json(row)
            for item in executed if item["error"] is None
            for row in item["results"]
        ]

        total = (
            self.total_prompt_tokens
            + self.total_completion_tokens
            + self.total_embedding_tokens
        )
        return {
            "answer":       answer,
            "cypher_query": cypher_str,
            "tokens": {
                "prompt_tokens":     self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "embedding_tokens":  self.total_embedding_tokens,
                "total_tokens":      total,
            },
            "token_history": self.token_history,
            "contexts":      contexts,
            "search_mode":   search_mode,
        }