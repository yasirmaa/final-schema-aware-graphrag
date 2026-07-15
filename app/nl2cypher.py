"""
app/nl2cypher.py
NL2Cypher Query Engine — Schema-Aware Adaptive Retrieval dengan Klausa Native SEARCH.
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship, Path
from app.core.config import settings

# ─────────────────────────────────────────────────────────────
# PROMPT UTAMA (Dipadatkan, Fokus pada Jalur Efisien & Anti-Halusinasi)
# ─────────────────────────────────────────────────────────────

CYPHER_SYSTEM_PROMPT = """Anda adalah mesin translasi NL2Cypher yang presisi untuk Neo4j Property Graph.
Tugas Anda: Mengonversi pertanyaan user menjadi satu atau beberapa Cypher query valid berdasarkan skema graf.

## Graph Schema
{graph_schema}

{search_capabilities_section}

## Aturan Ketat Penulisan Cypher:
1. NAMA PROPERTI & IDENTIFIER: Gunakan properti yang tertera eksplisit di bawah label node pada skema. Periksa kolom "Identifier:" untuk pencarian entitas unik. DILARANG KERAS menebak/mengarang nama properti.
2. DIRECT NODE ENTRY (OPTIMASI JALUR): Jika pertanyaan user merujuk pada entitas spesifik, langsung tembak node target menggunakan Inline Property Map jika memungkinkan (contoh: MATCH (c:Country {{commonName: 'Italy'}})). 
3. ALIAS & AKSES: Berikan alias pada setiap node (contoh: MATCH (c:Country)) dan selalu akses properti melalui alias tersebut (contoh: RETURN c.commonName).
4. AMANKAN APOSTROF: Jika string pencarian mengandung tanda petik tunggal, bungkus string tersebut menggunakan tanda petik dua (double-quote): `{{commonName: "People's Republic"}}`.
5. LIMIT: Tambahkan LIMIT 5 pada setiap query untuk menjaga performa, kecuali jika pertanyaan secara eksplisit meminta semua hasil. JANGAN PERNAH SET LIMIT 1.
6. TRANSLASI KEYWORD (BAHASA SESUAI SCHEMA): Jika pertanyaan menggunakan bahasa non-Inggris tetapi entitas/data di schema menggunakan bahasa Inggris, WAJIB terjemahkan entitas tersebut ke bahasa yang sesuai dengan isi database. Gunakan operator `IN` dengan array yang memuat sinonim keyword jika memfilter properti string.
7. MULTI QUERY: Jika pertanyaan butuh data dari lebih dari satu entitas terpisah:
   - Buat query terpisah untuk setiap entitas/data yang dibutuhkan.
   - Beri label deskriptif pada setiap query agar mudah diidentifikasi.
8. ANTI-HALUSINASI SKEMA (PROPERTI VS RELASI): DILARANG KERAS menggunakan Label, Relasi, atau Properti yang tidak ada di skema.
9. PENCEGAHAN CASE-SENSITIVE: Selalu gunakan fungsi `toLower()` pada pencarian string. Contoh: `WHERE toLower(c.commonName) = toLower('Laos')`. (Catatan: Hindari toLower pada Inline Property Map, gunakan klausa WHERE jika butuh toLower).
10. EXISTENCE CHECK FALLBACK:
Jika pertanyaan bertujuan memverifikasi keberadaan suatu fakta, relasi, atribut, atau nilai tertentu, WAJIB menghasilkan:
a. Query utama untuk memeriksa fakta yang ditanyakan.
b. Query fallback untuk mengambil fakta terkait yang dimiliki entitas target.
Query fallback harus tetap menggunakan label, relasi, dan properti yang ada pada skema.
Tujuan query fallback adalah menyediakan konteks alternatif apabila query utama menghasilkan nol baris (empty result).
Gunakan label snake_case yang berbeda untuk query utama dan query fallback.
11. FORMAT OUTPUT: Kembalikan HANYA berupa JSON array. Jangan berikan teks pembuka, penutup, atau penjelasan apa pun.
Format Output:
[
  {{ 
    "label": "nama_deskriptif_query_dalam_snake_case",
    "cypher": "MATCH ... RETURN ..."
  }}
]
"""


# ─────────────────────────────────────────────────────────────
# SEARCH CAPABILITIES SECTION (Menggunakan Klausa Native SEARCH Neo4j)
# ─────────────────────────────────────────────────────────────

SEARCH_CAPABILITIES_SECTION = """
## Neo4j Semantic Search & Hybrid Filtering (Index Aktif)
Runtime Parameters Otomatis Tersedia:
  $query_embedding : LIST<FLOAT> ({dims} dim)
  $query_text      : STRING

Panduan Memilih Mode Retrieval:
- MODE HYBRID (Vector + Filter): SELALU gunakan mode ini jika user mencari suatu entitas berdasarkan deskripsi, makna, topik, atau konteks naratif, bahkan jika pertanyaan tersebut disertai batasan waktu/angka/kategori secara bersamaan.
- MODE STRUCTURAL: HANYA gunakan mode ini jika pertanyaan MURNI bersifat matematis/agregasi (berapa jumlah, rata-rata) atau MURNI mencari 1 Identifier unik (seperti ID transaksi/Nama spesifik) tanpa unsur pencarian makna.

Sintaks Native Hybrid Search (Domain-Agnostic):
PENTING: Gunakan nama index vektor secara literal, yaitu `{vec_index_name}`.

MATCH (n:LabelTarget)
SEARCH n IN (VECTOR INDEX {vec_index_name} FOR $query_embedding LIMIT 20)
WHERE n.property_name IN ['VALUE_1', 'VALUE_2'] AND n.numeric_property < batas_angka
RETURN n... LIMIT 5
"""


# ─────────────────────────────────────────────────────────────
# PROMPTS LAINNYA & SCHEMA BUILDER (DIPERTAHANKAN SESUAI PERBAIKAN SEBELUMNYA)
# ─────────────────────────────────────────────────────────────

CYPHER_FIX_PROMPT = """Anda adalah ahli Neo4j Cypher. Perbaiki Cypher query berikut agar valid sesuai skema graf.

Pertanyaan asal   : {question}
Label query      : {label}
Cypher bermasalah:
{cypher}
Error dari Neo4j :
{error}

## Graph Schema
{graph_schema}

Bungkus string pencarian ber-apostrof dengan double quote. Kembalikan HANYA JSON array tanpa teks penjelasan apa pun.
[
    {{
        "label": "nama_deskriptif_query",
        "cypher": "MATCH ... RETURN ..."
    }}
]"""

ANSWER_SYSTEM_PROMPT = """Kamu adalah asisten yang membantu menjawab pertanyaan berdasarkan data hasil database graf.
Instruksi:
1. Jawab HANYA berdasarkan konteks data yang diberikan.
2. Jika jawaban tidak ada dalam konteks, katakan "Saya tidak menemukan informasi tersebut dalam data". 
3. Jawab secara ringkas, padat, dan langsung pada intinya."""


def build_graph_schema_str(mapping: dict) -> str:
    lines: list[str] = []
    ctx = mapping.get("context", "")
    if ctx:
        lines.append(f"Dataset Context: {ctx}\n")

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

    if "entities" in mapping:
        for entity in mapping["entities"]:
            _print_entity(entity)
            lines.append("\n" + "─" * 40 + "\n")
        if mapping.get("cross_relations"):
            lines.append("Cross Relations (Relasi Antar Entity):")
            for cr in mapping["cross_relations"]:
                lines.append(f"   (:{cr['from_label']})-[:{cr['relation']}]->(:{cr['to_label']}) ON MATCH {cr.get('match_property', 'N/A')}")
    else:
        _print_entity(mapping)

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# ENGINE RUNNER (Penyesuaian Deteksi SEARCH Klausa)
# ─────────────────────────────────────────────────────────────

class NL2CypherEngine:
    def __init__(
        self,
        neo4j_uri:      str,
        neo4j_user:     str,
        neo4j_password: str,
        mapping:        dict,
        api_key:        str | None = None,
        max_retries:    int = 2,
        vec_index_name: str | None = None,
        ft_index_name:  str | None = None,
        node_label:     str | None = None,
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

        self.total_prompt_tokens:     int = 0
        self.total_completion_tokens: int = 0
        self.total_embedding_tokens:  int = 0
        self.token_history: list[dict] = []

    def close(self):
        self.driver.close()

    def _serialize_value(self, value) -> object:
        if isinstance(value, Node):
            return {k: self._serialize_value(v) for k, v in dict(value).items()}
        if isinstance(value, Relationship):
            return {"_type": value.type, **{k: self._serialize_value(v) for k, v in dict(value).items()}}
        if isinstance(value, Path):
            return [self._serialize_value(n) for n in value.nodes]
        if isinstance(value, list):
            return [self._serialize_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        return value

    def _serialize_row(self, row: dict) -> dict:
        return {k: self._serialize_value(v) for k, v in row.items()}

    def _safe_json(self, row: dict) -> str:
        try:
            return json.dumps(row, ensure_ascii=False)
        except TypeError:
            return json.dumps({k: str(v) for k, v in row.items()}, ensure_ascii=False)

    def _embed_query(self, text: str) -> tuple[list[float], int]:
        resp   = self.client.embeddings.create(model=settings.EMBEDDING_MODEL, input=[text])
        tokens = resp.usage.total_tokens
        self.total_embedding_tokens += tokens
        self.token_history.append({
            "step": "embed_query", "model": settings.EMBEDDING_MODEL,
            "prompt_tokens": 0, "completion_tokens": 0, "embedding_tokens": tokens, "total_tokens": tokens,
        })
        return resp.data[0].embedding, tokens

    def _build_system_prompt(self) -> str:
        if self.search_enabled:
            capabilities = SEARCH_CAPABILITIES_SECTION.format(
                dims=settings.EMBEDDING_DIMENSIONS,
                vec_index_name=self.vec_index_name
            )
        else:
            capabilities = ""
                
        return CYPHER_SYSTEM_PROMPT.replace(
            "{graph_schema}", self.schema_str
        ).replace(
            "{search_capabilities_section}", capabilities
        )

    def _sanitize_cypher(self, cypher: str) -> str:
        def replace_single_quoted(match: re.Match) -> str:
            content = match.group(1)
            return f'"{content}"' if "'" in content else f"'{content}'"
        return re.sub(r"'([^']*)'", replace_single_quoted, cypher)

    def generate_cyphers(self, question: str) -> list[dict]:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user",   "content": question},
        ]
        response = self.client.chat.completions.create(model=settings.LLM_MODEL, messages=messages, max_completion_tokens=1000)

        pt = response.usage.prompt_tokens # type: ignore
        ct = response.usage.completion_tokens # type: ignore
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step": "generate_cyphers", "model": settings.LLM_MODEL,
            "prompt_tokens": pt, "completion_tokens": ct, "embedding_tokens": 0, "total_tokens": response.usage.total_tokens, # type: ignore
        })

        raw = (response.choices[0].message.content or "").strip().replace("```json", "").replace("```", "").strip()
        json_match = re.search(r'\[.*\]', raw, re.DOTALL)
        if json_match: raw = json_match.group(0)

        try:
            parsed = json.loads(raw)
            return [parsed] if isinstance(parsed, dict) else parsed
        except json.JSONDecodeError:
            try:
                return json.loads(raw.replace("\\'", "'")) if isinstance(json.loads(raw.replace("\\'", "'")), list) else [json.loads(raw.replace("\\'", "'"))]
            except json.JSONDecodeError:
                pass
            return [{"label": "fallback_query", "cypher": raw}]

    def fix_cypher(self, question: str, item: dict, error: str) -> dict:
        prompt = CYPHER_FIX_PROMPT.format(question=question, label=item["label"], cypher=item["cypher"], error=error, graph_schema=self.schema_str)
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user",   "content": prompt},
        ]
        response = self.client.chat.completions.create(model=settings.LLM_MODEL, messages=messages, max_completion_tokens=500)

        pt = response.usage.prompt_tokens # type: ignore
        ct = response.usage.completion_tokens # type: ignore
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step": "fix_cypher", "model": settings.LLM_MODEL,
            "prompt_tokens": pt, "completion_tokens": ct, "embedding_tokens": 0, "total_tokens": response.usage.total_tokens, # type: ignore
        })

        raw = (response.choices[0].message.content or "").strip().replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and len(parsed) > 0: parsed = parsed[0]
            if isinstance(parsed, dict) and "cypher" in parsed: return parsed
        except json.JSONDecodeError:
            pass
        return item

    def execute_cypher(self, cypher: str, params: dict | None = None) -> list[dict]:
        with self.driver.session(database=settings.NEO4J_DATABASE) as session:
            result = session.run(cypher, **(params or {})) # type: ignore
            return [self._serialize_row(dict(r)) for r in result]

    def execute_all(self, question: str, cypher_list: list[dict], verbose: bool = True, query_params: dict | None = None) -> list[dict]:
        executed: list[dict] = []
        params = query_params or {}

        for item in cypher_list:
            label  = item["label"]
            cypher = item["cypher"]
            cypher_stripped = cypher.strip().upper()

            if not (cypher_stripped.startswith("MATCH") or cypher_stripped.startswith("CALL") or cypher_stripped.startswith("WITH")):
                executed.append({"label": label, "cypher": cypher, "results": [], "error": "Invalid Cypher: tidak dimulai dengan MATCH/CALL/WITH"})
                continue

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
                    # Tambahkan baris ini untuk melihat error asli dari Neo4j:
                    print(f"\n[DEBUG ERROR] Attempt {attempt}")
                    print(f"[DEBUG ERROR] Cypher: {cypher}")
                    print(f"[DEBUG ERROR] Pesan: {error}\n")
                    if attempt < self.max_retries:
                        print(cypher)
                        fixed  = self.fix_cypher(question, {"label": label, "cypher": cypher}, error)
                        cypher = self._sanitize_cypher(fixed.get("cypher", cypher))

            executed.append({"label": label, "cypher": cypher, "results": rows, "error": error})
        return executed

    def synthesize_answer(self, question: str, executed: list[dict]) -> str:
        context = f"Pertanyaan: {question}\n\n"
        for item in executed:
            context += f"--- Query: {item['label']} ---\nCypher:\n{item['cypher']}\n"
            if item["error"]: context += f"Status: GAGAL — {item['error']}\n\n"
            else: context += f"Hasil ({len(item['results'])} baris):\n" + json.dumps(item["results"], indent=2, ensure_ascii=False) + "\n\n"

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user",   "content": context},
        ]
        response = self.client.chat.completions.create(model=settings.LLM_MODEL, messages=messages, max_completion_tokens=800)

        pt = response.usage.prompt_tokens # type: ignore
        ct = response.usage.completion_tokens # type: ignore
        self.total_prompt_tokens     += pt
        self.total_completion_tokens += ct
        self.token_history.append({
            "step": "synthesize_answer", "model": settings.LLM_MODEL,
            "prompt_tokens": pt, "completion_tokens": ct, "embedding_tokens": 0, "total_tokens": response.usage.total_tokens, # type: ignore
        })
        return (response.choices[0].message.content or "").strip()

    def query(self, question: str, verbose: bool = True) -> dict:
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_embedding_tokens  = 0
        self.token_history           = []

        query_params: dict = {}
        if self.search_enabled:
            embedding, _ = self._embed_query(question)
            query_params = {"query_embedding": embedding, "vec_index_name": self.vec_index_name, "ft_index_name": self.ft_index_name, "query_text": question}

        cypher_list = self.generate_cyphers(question)
        executed = self.execute_all(question, cypher_list, verbose=verbose, query_params=query_params)

        if all(item["error"] is not None for item in executed):
            return self._build_result("❌ Semua query gagal. Tidak ada data untuk menjawab.", executed)
        if all(len(item["results"]) == 0 for item in executed if item["error"] is None):
            return self._build_result("Tidak ada data ditemukan untuk pertanyaan ini.", executed)

        answer = self.synthesize_answer(question, executed)
        return self._build_result(answer, executed)

    def retrieve_contexts_only(self, question: str, verbose: bool = True) -> dict:
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_embedding_tokens  = 0
        self.token_history           = []

        query_params: dict = {}
        if self.search_enabled:
            embedding, _ = self._embed_query(question)
            query_params = {"query_embedding": embedding, "vec_index_name": self.vec_index_name, "ft_index_name": self.ft_index_name, "query_text": question}

        cypher_list = self.generate_cyphers(question)
        executed    = self.execute_all(question, cypher_list, verbose=verbose, query_params=query_params)
        cypher_str  = " | ".join(item["cypher"] for item in executed)

        total = self.total_prompt_tokens + self.total_completion_tokens + self.total_embedding_tokens
        token_summary = {"prompt_tokens": self.total_prompt_tokens, "completion_tokens": self.total_completion_tokens, "embedding_tokens": self.total_embedding_tokens, "total_tokens": total}

        if all(item["error"] is not None for item in executed):
            return {"contexts": [], "cypher_query": cypher_str, "tokens": token_summary, "token_history": self.token_history, "status": "failed"}

        contexts = [self._safe_json(row) for item in executed if item["error"] is None for row in item["results"]]
        return {"contexts": contexts, "cypher_query": cypher_str, "tokens": token_summary, "token_history": self.token_history, "status": "ok" if contexts else "empty"}

    # ── PERUBAHAN: Sinkronisasi Deteksi Kata Kunci SEARCH Native ───────
    def _detect_search_mode(self, executed: list[dict]) -> str:
        """Deteksi strategi berdasarkan klausa/prosedur yang tertulis."""
        cyphers = " ".join(item["cypher"] for item in executed).lower()
        has_vector   = "db.index.vector" in cyphers or "search " in cyphers
        has_fulltext = "db.index.fulltext" in cyphers
        if has_vector and has_fulltext: return "hybrid"
        if has_vector: return "vector"
        if has_fulltext: return "fulltext"
        return "structural"

    def _build_result(self, answer: str, executed: list[dict]) -> dict:
        cypher_str  = " | ".join(item["cypher"] for item in executed)
        search_mode = self._detect_search_mode(executed)
        contexts    = [self._safe_json(row) for item in executed if item["error"] is None for row in item["results"]]
        total       = self.total_prompt_tokens + self.total_completion_tokens + self.total_embedding_tokens
        return {
            "answer": answer, "cypher_query": cypher_str,
            "tokens": {"prompt_tokens": self.total_prompt_tokens, "completion_tokens": self.total_completion_tokens, "embedding_tokens": self.total_embedding_tokens, "total_tokens": total},
            "token_history": self.token_history, "contexts": contexts, "search_mode": search_mode,
        }