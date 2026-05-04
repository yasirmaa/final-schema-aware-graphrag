"""
Step 5: NL2Cypher Query Engine
User tanya natural language → LLM generate Cypher(s) → eksekusi → jawaban.

Pendekatan: Multi-Cypher Sequential
  - LLM mengembalikan JSON array of Cyphers
  - Setiap Cypher dieksekusi satu per satu
  - Semua hasil dikirim ke LLM untuk jawaban akhir natural language

[v2] Tambahan: Vector Search Support
  - Jika index_name disuplai, query user di-embed otomatis sebelum generate Cypher
  - $query_embedding dan $index_name tersedia sebagai Cypher parameter
  - LLM memutuskan sendiri kapan pakai vector search vs Cypher struktural
  - Tidak ada path retrieval terpisah — satu Cypher bisa gabungkan keduanya
"""

import json
import os
from openai import OpenAI
from neo4j import GraphDatabase
import tiktoken


# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

EMBED_MODEL      = "text-embedding-3-small"
EMBED_DIMENSIONS = 1536


# ─────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────

CYPHER_SYSTEM_PROMPT = """Anda adalah ahli Neo4j Cypher Query Language.
Tugas Anda: mengkonversi pertanyaan natural language menjadi satu atau lebih Cypher query yang valid dan benar.

## Graph Schema
{graph_schema}

## Aturan Wajib Penulisan Cypher

### 1. IDENTIFIER — WAJIB gunakan property identifier dari schema
Setiap node di schema memiliki baris "Identifier : <nama_property>".
Gunakan nama tersebut saat melakukan filter atau match berdasarkan nama entitas.
 
  CONTOH — jika schema menunjukkan:
    Node Utama: (:Country)
    Identifier : commonName
  Maka:
    BENAR : MATCH (c:Country {{commonName: 'Indonesia'}})
    SALAH : MATCH (c:Country {{name: 'Indonesia'}})     ← 'name' tidak ada di schema
    SALAH : MATCH (c:Country {{country: 'Indonesia'}})  ← bukan identifier
 
  CONTOH — jika schema menunjukkan:
    Node Utama: (:CountryStats)
    Identifier : country
  Maka:
    BENAR : MATCH (c:CountryStats {{country: 'Afghanistan'}})
    SALAH : MATCH (c:CountryStats {{name: 'Afghanistan'}})
 
### 2. RETURN — gunakan property yang ADA di schema
Sebelum menulis RETURN, periksa daftar Properties di schema.
Jika property tidak ada di daftar, JANGAN gunakan.
   - Nama property bersifat case-sensitive
   - Jangan mengarang property yang tidak ada di schema
 
  CONTOH: jika schema tidak punya 'name', jangan RETURN c.name
  Gunakan identifier atau property lain yang tercantum.

### 3. ALIAS — SELALU beri alias pada setiap node di MATCH
   BENAR : MATCH (c:Country)
   SALAH : MATCH (:Country)

### 4. PROPERTY — SELALU akses via alias, BUKAN langsung
   BENAR : RETURN avg(c.deaths), sum(c.cases), c.name
   SALAH : RETURN avg(deaths), sum(cases), name

### 5. AGREGASI — gunakan fungsi Neo4j.
   sum(c.cases), avg(c.deaths), count(c), min(c.population), max(c.cases)

### 6. LIMIT — untuk pertanyaan superlative (terbanyak, terkecil, tertinggi, terendah)
Ambil minimal 5 data, bukan hanya 1. Tujuannya memberikan konteks yang lebih baik,
terutama jika ada nilai yang sama di beberapa record.
  BENAR : ORDER BY c.area ASC  LIMIT 5
  SALAH : ORDER BY c.area ASC  LIMIT 1

### 7. ORDER BY — Gunakan Sorting untuk setiap pertanyaan. Sesuaikan dengan konteks pertanyaan (misal: kasus terbanyak → ORDER BY c.cases DESC), jika tidak jelas, gunakan ORDER BY pada identifier (misal: c.name) untuk konsistensi.

### 8. FILTER
   BENAR : WHERE c.continent = 'Asia'
   SALAH : WHERE continent = 'Asia'

### 9. MULTI NODE — jika butuh data dari node berelasi
   MATCH (c:Country)-[:HAS_CURRENCY]->(cur:Currency)
   RETURN c.name, cur.name

### 10. JOIN NODE — SELALU gunakan pola relasi, JANGAN join via property
   BENAR : MATCH (c:Country)-[:HAS_COUNTRY_INFO]->(ci:CountryInfo)
           RETURN c.name, ci.iso3
   SALAH : MATCH (c:Country) MATCH (ci:CountryInfo) WHERE ci.id = c.id

### 11. SUBQUERY / NILAI REFERENSI — gunakan WITH, BUKAN nested MATCH di WHERE
   BENAR : MATCH (ref:Country {{name: 'Afghanistan'}})
           WITH ref.recovered AS ref_val
           MATCH (c:Country)
           WHERE c.recovered > ref_val
           RETURN c.name, c.recovered
   SALAH : WHERE c.recovered > (MATCH (af:Country) WHERE af.name = '...' RETURN af.recovered)

### 12. MULTI QUERY — jika pertanyaan butuh data dari lebih dari satu entitas terpisah
   - Buat query terpisah untuk setiap entitas/data yang dibutuhkan
   - Beri label deskriptif pada setiap query agar mudah diidentifikasi
   - KHUSUSNYA untuk relasi berbasis array atau perbandingan antara dua entitas
   
   Contoh: "Siapa pemilik dan semua menu di Cibus?" → 2 query:
     Query 1 (label: "data_pemilik") → ambil data owner
     Query 2 (label: "data_menu")   → ambil semua menu
   
   Contoh: "Apakah A dan B berbatasan?" → 2 query:
     Query 1 (label: "batas_a") → MATCH (x:Country {{commonName: 'A'}}) RETURN x.borders
     Query 2 (label: "batas_b") → MATCH (y:Country {{commonName: 'B'}}) RETURN y.borders

### 13. DISAMBIGUATION (WAJIB)
Jika sebuah nilai bisa masuk ke lebih dari satu property (misal: region vs subregion), Buatkan Multi Query.

### 14. OUTPUT FORMAT — kembalikan HANYA JSON array, tanpa penjelasan, markdown, atau backtick
    Format wajib:
    [
      {{
        "label": "nama_deskriptif_query",
        "cypher": "MATCH ... RETURN ..."
      }}
    ]
    - Jika cukup satu query, tetap kembalikan sebagai array dengan satu elemen
    - label menggunakan snake_case, deskriptif, tanpa spasi
    
CATATAN PENTING TENTANG ARRAY PROPERTIES:
    Ketika property adalah array (borders, languages, currencies, dll):
    - JANGAN coba filter/match dengan mengecek apakah nilai scalar ada di array menggunakan WHERE ... IN
    - Gunakan MULTI QUERY untuk fetch array values terpisah
    - LLM akan membandingkan hasil di tahap answer synthesis
    - Ini lebih reliable daripada mencoba match kode negara dengan nama lengkap, dll

## Contoh Output

Pertanyaan: "Rata-rata kematian per negara?"
Output:
[
  {{
    "label": "rata_rata_kematian",
    "cypher": "MATCH (c:Country) RETURN avg(c.deaths) AS rata_rata_kematian"
  }}
]

Pertanyaan: "Bandingkan total kasus Afghanistan dan Albania"
Output:
[
  {{
    "label": "kasus_afghanistan",
    "cypher": "MATCH (c:Country {{name: 'Afghanistan'}}) RETURN c.name, c.cases"
  }},
  {{
    "label": "kasus_albania",
    "cypher": "MATCH (c:Country {{name: 'Albania'}}) RETURN c.name, c.cases"
  }}
]

Pertanyaan: "Apakah Indonesia dan Malaysia berbatasan langsung?"
Output (multi-query, bukan single query dengan WHERE):
[
  {{
    "label": "batas_indonesia",
    "cypher": "MATCH (c:Country {{commonName: 'Indonesia'}}) RETURN c.commonName, c.borders"
  }},
  {{
    "label": "batas_malaysia",
    "cypher": "MATCH (c:Country {{commonName: 'Malaysia'}}) RETURN c.commonName, c.borders"
  }}
]
{vector_search_section}"""


# ─────────────────────────────────────────────────────────────
# VECTOR SEARCH RULES — diinjeksi ke prompt jika index tersedia
# ─────────────────────────────────────────────────────────────

VECTOR_SEARCH_RULES = """
### 15. VECTOR SEARCH — untuk pertanyaan semantik/konseptual

Parameter yang SELALU tersedia saat vector index aktif:
  - $query_embedding : LIST<FLOAT> {dims} dim — embedding pertanyaan user (JANGAN re-embed di Cypher)
  - $index_name      : STRING — nama vector index (SELALU pakai variabel ini, JANGAN hardcode string)

Gunakan vector search JIKA pertanyaan:
  - Bersifat konseptual/deskriptif tanpa nilai literal spesifik
    Contoh: "negara kepulauan", "negara dengan ekonomi kuat", "kota padat penduduk"
  - Membutuhkan kemiripan makna/semantik, bukan exact match property
  - Menggunakan kata sifat atau konsep umum yang tidak ada sebagai nilai property eksak

JANGAN gunakan vector search JIKA:
  - Pertanyaan menyebut nama/nilai eksak ("Indonesia", "Asia", populasi > 100 juta)
  - Pertanyaan adalah agregasi ("rata-rata", "total", "berapa jumlah", "count")
  - Perbandingan dua entitas yang sudah diketahui namanya secara eksplisit
  - Filter eksak di schema sudah cukup menjawab (WHERE c.region = 'Asia')

Pola Cypher yang tersedia:

// 1. Vector search murni — top-K node paling mirip semantik
CALL db.index.vector.queryNodes($index_name, 5, $query_embedding)
YIELD node AS c, score
RETURN c.<identifier_property>, score
ORDER BY score DESC

// 2. Vector search + graph traversal (PALING POWERFUL — gabungan semantik + relasi)
CALL db.index.vector.queryNodes($index_name, 5, $query_embedding)
YIELD node AS c, score
MATCH (c)-[:REL_TYPE]->(related:RelatedLabel)
RETURN c.<identifier_property>, collect(DISTINCT related.<prop>) AS data, score
ORDER BY score DESC

// 3. Vector search + post-filter properti (filter setelah ANN)
CALL db.index.vector.queryNodes($index_name, 10, $query_embedding)
YIELD node AS c, score
WHERE c.<property> = '<nilai_eksak>'
RETURN c.<identifier_property>, c.<property>, score
ORDER BY score DESC

CATATAN: Ganti <identifier_property>, <property>, REL_TYPE, RelatedLabel
         dengan nama yang ada di schema. Gunakan LIMIT yang masuk akal (5-10).
""".format(dims=EMBED_DIMENSIONS)


# ─────────────────────────────────────────────────────────────
# PROMPTS LAINNYA (tidak berubah)
# ─────────────────────────────────────────────────────────────

CYPHER_FIX_PROMPT = """Cypher berikut menghasilkan error saat dijalankan di Neo4j.

Pertanyaan asal  : {question}
Label query      : {label}
Cypher bermasalah:
{cypher}

Error:
{error}

## Graph Schema
{graph_schema}

Perbaiki Cypher tersebut mengikuti semua aturan yang berlaku.
Kembalikan HANYA JSON object dengan format:
{{
  "label": "{label}",
  "cypher": "<cypher yang sudah diperbaiki>"
}}
"""

ANSWER_SYSTEM_PROMPT = """
Anda adalah asisten yang menjawab pertanyaan berdasarkan hasil query database.
Gunakan Bahasa Indonesia yang jelas, ringkas, dan informatif.
Aturan dalam menjawab:
1. Gunakan hanya data yang diberikan sebagai sumber utama.
2. Format angka besar dengan pemisah ribuan (contoh: 1.000.000).
3. Jika hasil query kosong atau null:
   * Sampaikan bahwa data tidak tersedia di database.
   * Berikan informasi umum yang relevan dari pengetahuan Anda (jika memungkinkan).
Pengolahan hasil query:
4. Jika hasil sedikit (≤ 20 data):
* Tampilkan data secara lengkap dan terstruktur.
5. Jika hasil banyak (> 20 data):
   * Jangan tampilkan semua data satu per satu.
   * Sajikan ringkasan insight utama (misalnya jumlah total, pola, perbandingan penting).
   * Tampilkan maksimal 10–15 contoh data yang paling relevan (misalnya nilai terbesar atau yang paling representatif).
   * Sebutkan bahwa masih ada data lain yang tidak ditampilkan.
6. Jika data berupa daftar panjang:
   * Fokus pada insight, tren, atau perbandingan yang menjawab pertanyaan.
   * Hindari enumerasi panjang yang tidak memberikan nilai tambah.
Format jawaban:
7. Gunakan format yang rapi dan mudah dibaca (penomoran atau bullet points jika perlu).
8. Utamakan kejelasan dan efisiensi, hindari jawaban terlalu panjang tanpa nilai tambah.
9. Jika pengguna secara eksplisit meminta "tampilkan semua data", maka tampilkan seluruh data, namun tetap perhatikan batasan panjang output dan beri peringatan jika data sangat banyak.
"""


# ─────────────────────────────────────────────────────────────
# SCHEMA BUILDER
# ─────────────────────────────────────────────────────────────

def build_graph_schema_str(mapping: dict) -> str:
    lines = []
    ctx = mapping.get('context', '')
    if ctx:
        lines.append(f"Dataset: {ctx}\n")

    main = mapping['main_node']
    lines.append(f"Node Utama: (:{main['label']})")
    lines.append(f"  Identifier : {main['identifier_property']}")
    lines.append("  Properties (akses via alias, contoh: c.cases):")
    for p in main.get('properties', []):
        lines.append(f"    - {p['property_name']} ({p['type']})")

    for node in mapping.get('related_nodes', []):
        lines.append(f"\nNode: (:{node['label']})")
        lines.append(f"  Relasi dari {main['label']}: [:{node['relation']}]")
        lines.append("  Properties:")
        for p in node.get('properties', []):
            lines.append(f"    - {p['property_name']} ({p['type']})")

    for ref in mapping.get('reference_relations', []):
        lines.append(
            f"\nRelasi Referensi: "
            f"(:{main['label']})-[:{ref['relation']}]->(:{ref['target_label']})"
        )

    return '\n'.join(lines)


# ─────────────────────────────────────────────────────────────
# TOKEN COUNTER
# ─────────────────────────────────────────────────────────────

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4


# ─────────────────────────────────────────────────────────────
# ENGINE
# ─────────────────────────────────────────────────────────────

class NL2CypherEngine:

    def __init__(
        self,
        neo4j_uri:     str,
        neo4j_user:    str,
        neo4j_password: str,
        mapping:       dict,
        api_key:       str | None = None,
        max_retries:   int = 2,
        # ── Vector search (opsional) ──────────────────────────
        index_name:    str | None = None,   # misal: "vec_country"
        node_label:    str | None = None,   # misal: "Country"
    ):
        self.driver      = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.mapping     = mapping
        self.client      = OpenAI(api_key=api_key or os.environ.get('OPENAI_API_KEY'))
        self.schema_str  = build_graph_schema_str(mapping)
        self.max_retries = max_retries

        # Vector search config
        self.index_name = index_name
        self.node_label = node_label
        self.vector_enabled = index_name is not None

        # Token tracking
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.token_history: list[dict] = []

    def close(self):
        self.driver.close()

    # ── Vector: embed query ───────────────────────────────────

    def _embed_query(self, text: str) -> list[float]:
        """
        Embed teks query user → LIST<FLOAT> 1536 dimensi.
        Dipanggil sekali di awal query() jika vector_enabled.
        """
        resp = self.client.embeddings.create(
            model=EMBED_MODEL,
            input=[text],
        )
        return resp.data[0].embedding

    # ── Build system prompt ───────────────────────────────────

    def _build_system_prompt(self) -> str:
        """
        Inject graph schema + vector search rules (jika enabled) ke prompt.
        """
        vector_section = VECTOR_SEARCH_RULES if self.vector_enabled else ""

        return (
            CYPHER_SYSTEM_PROMPT
            .replace("{graph_schema}", self.schema_str)
            .replace("{vector_search_section}", vector_section)
        )

    # ── Generate ──────────────────────────────────────────────

    def generate_cyphers(self, question: str) -> list[dict]:
        """
        Minta LLM generate satu atau lebih Cypher query.
        Return: [{"label": "...", "cypher": "..."}, ...]
        """
        system_prompt = self._build_system_prompt()

        response = self.client.chat.completions.create(
            model='gpt-4o',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user',   'content': question},
            ],
            temperature=0,
            max_tokens=1000,
        )

        prompt_tokens     = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        self.total_prompt_tokens     += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.token_history.append({
            "step":              "generate_cyphers",
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        })

        raw = (response.choices[0].message.content or '').strip()
        raw = raw.replace('```json', '').replace('```', '').strip()

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                parsed = [parsed]
            return parsed
        except json.JSONDecodeError:
            print("  ⚠️  LLM tidak mengembalikan JSON valid, mencoba parsing fallback...")
            return [{"label": "fallback_query", "cypher": raw}]

    # ── Fix / Retry ───────────────────────────────────────────

    def fix_cypher(self, question: str, item: dict, error: str) -> dict:
        """Kirim Cypher error ke LLM untuk diperbaiki."""
        prompt = CYPHER_FIX_PROMPT.format(
            question=question,
            label=item['label'],
            cypher=item['cypher'],
            error=error,
            graph_schema=self.schema_str,
        )
        response = self.client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': self._build_system_prompt()},
                {'role': 'user',   'content': prompt},
            ],
            temperature=0,
            max_tokens=500,
        )

        prompt_tokens     = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        self.total_prompt_tokens     += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.token_history.append({
            "step":              "fix_cypher",
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        })

        raw = (response.choices[0].message.content or '').strip()
        raw = raw.replace('```json', '').replace('```', '').strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return item

    # ── Execute ───────────────────────────────────────────────

    def execute_cypher(self, cypher: str, params: dict | None = None) -> list[dict]:
        """
        Eksekusi satu Cypher query.
        params: dict berisi semua parameter Cypher, termasuk $query_embedding dan $index_name
                jika vector search digunakan.
        """
        with self.driver.session() as session:
            result = session.run(cypher, **(params or {}))
            return [dict(r) for r in result]

    def execute_all(
        self,
        question:     str,
        cypher_list:  list[dict],
        verbose:      bool = True,
        query_params: dict | None = None,
    ) -> list[dict]:
        """
        Eksekusi semua Cypher satu per satu dengan retry pada error.
        query_params: diteruskan ke setiap execute_cypher (berisi query_embedding, index_name, dll).

        Return list of:
          {"label": "...", "cypher": "...", "results": [...], "error": None or str}
        """
        executed = []
        params   = query_params or {}

        for item in cypher_list:
            label  = item['label']
            cypher = item['cypher']
            error  = None
            rows: list[dict] = []

            for attempt in range(self.max_retries + 1):
                try:
                    rows  = self.execute_cypher(cypher, params)
                    error = None
                    break
                except Exception as e:
                    error = str(e)
                    if attempt < self.max_retries:
                        if verbose:
                            print(f"  ⚠️  [{label}] Error (attempt {attempt+1}), mencoba fix...")
                        fixed  = self.fix_cypher(question, {"label": label, "cypher": cypher}, error)
                        cypher = fixed.get('cypher', cypher)
                        if verbose:
                            print(f"  🔧 Cypher diperbaiki:\n     {cypher}")
                    else:
                        rows = []
                        if verbose:
                            print(f"  ❌ [{label}] Gagal setelah {self.max_retries + 1} percobaan.")

            executed.append({
                "label":   label,
                "cypher":  cypher,
                "results": rows,
                "error":   error,
            })

        return executed

    # ── Synthesize ────────────────────────────────────────────

    def synthesize_answer(self, question: str, executed: list[dict]) -> str:
        context = f"Pertanyaan: {question}\n\n"

        for item in executed:
            context += f"--- Query: {item['label']} ---\n"
            context += f"Cypher:\n{item['cypher']}\n"

            if item['error']:
                context += f"Status: GAGAL — {item['error']}\n\n"
            else:
                context += f"Hasil ({len(item['results'])} baris):\n"
                context += json.dumps(item['results'], indent=2, ensure_ascii=False)
                context += "\n\n"

        response = self.client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': ANSWER_SYSTEM_PROMPT},
                {'role': 'user',   'content': context},
            ],
            temperature=0.3,
            max_tokens=800,
        )

        prompt_tokens     = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        self.total_prompt_tokens     += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.token_history.append({
            "step":              "synthesize_answer",
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        })

        return (response.choices[0].message.content or '').strip()

    # ── Main Query ────────────────────────────────────────────

    def query(self, question: str, verbose: bool = True) -> dict:
        """
        Main query method.

        Alur jika vector_enabled=True:
          1. Embed question → query_embedding
          2. Generate Cyphers (LLM tahu $query_embedding + $index_name tersedia)
          3. Execute semua Cypher dengan query_embedding + index_name sebagai params
          4. Synthesize jawaban akhir

        Alur jika vector_enabled=False (backward compatible):
          1. Generate Cyphers
          2. Execute
          3. Synthesize

        Return: {
            "answer": str,
            "cypher_query": str,
            "tokens": {"prompt_tokens", "completion_tokens", "total_tokens"},
            "token_history": [...],
            "contexts": [...],
            "vector_enabled": bool,
        }
        """
        print(f"\n{'='*60}")
        print(f"❓ {question}")
        if self.vector_enabled:
            print(f"   [vector index: {self.index_name}]")
        print(f"{'='*60}")

        # Reset token counters
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.token_history           = []

        # ── Step 1: Embed query (jika vector enabled) ─────────
        query_params: dict = {}
        if self.vector_enabled:
            print("  🔢 Embedding query...")
            query_embedding = self._embed_query(question)
            query_params = {
                "query_embedding": query_embedding,
                "index_name":      self.index_name,
            }

        # ── Step 2: Generate Cyphers ──────────────────────────
        cypher_list = self.generate_cyphers(question)

        if verbose:
            print(f"\n🔍 {len(cypher_list)} Cypher(s) digenerate:")
            for i, item in enumerate(cypher_list, 1):
                print(f"  [{i}] label : {item['label']}")
                print(f"       cypher: {item['cypher']}")

        # ── Step 3: Execute ───────────────────────────────────
        executed = self.execute_all(
            question,
            cypher_list,
            verbose=verbose,
            query_params=query_params,
        )

        if verbose:
            print(f"\n📊 Raw Results:")
            for item in executed:
                if item['error']:
                    print(f"  [{item['label']}] ❌ Error: {item['error']}")
                else:
                    print(f"  [{item['label']}] {len(item['results'])} baris:")
                    for r in item['results'][:5]:
                        print(f"    {r}")
                    if len(item['results']) > 5:
                        print(f"    ... dan {len(item['results'])-5} baris lainnya")

        # ── Step 4: Early exit — semua gagal ──────────────────
        all_failed = all(item['error'] is not None for item in executed)
        if all_failed:
            msg = "❌ Semua query gagal dieksekusi. Tidak ada data untuk menjawab pertanyaan."
            print(f"\n{msg}")
            return self._build_result(msg, executed)

        # ── Step 5: Early exit — semua kosong ─────────────────
        all_empty = all(
            len(item['results']) == 0
            for item in executed
            if item['error'] is None
        )
        if all_empty:
            msg = "Tidak ada data ditemukan untuk pertanyaan ini."
            print(f"\n{msg}")
            return self._build_result(msg, executed)

        # ── Step 6: Synthesize ────────────────────────────────
        answer = self.synthesize_answer(question, executed)
        print(f"\n💬 Jawaban:\n{answer}")

        return self._build_result(answer, executed)

    # ── Helper: build return dict ─────────────────────────────

    def _build_result(self, answer: str, executed: list[dict]) -> dict:
        cypher_str = " | ".join(item['cypher'] for item in executed)
        contexts   = [
            json.dumps(row, ensure_ascii=False)
            for item in executed
            if item['error'] is None
            for row in item['results']
        ]
        return {
            "answer":         answer,
            "cypher_query":   cypher_str,
            "tokens": {
                "prompt_tokens":     self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens":      self.total_prompt_tokens + self.total_completion_tokens,
            },
            "token_history":  self.token_history,
            "contexts":       contexts,
            "vector_enabled": self.vector_enabled,
        }


# ─────────────────────────────────────────────────────────────
# ENTRY POINT (testing standalone)
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()

    test_mapping = {
        'context': 'Data statistik COVID-19 per negara',
        'main_node': {
            'label': 'Country',
            'identifier_field': 'country',
            'identifier_property': 'name',
            'properties': [
                {'field': 'cases',     'property_name': 'cases',     'type': 'number'},
                {'field': 'deaths',    'property_name': 'deaths',    'type': 'number'},
                {'field': 'continent', 'property_name': 'continent', 'type': 'string'},
            ]
        },
        'related_nodes': [],
        'reference_relations': []
    }

    engine = NL2CypherEngine(
        neo4j_uri=os.environ.get('NEO4J_URI',      'bolt://127.0.0.1:7687'),
        neo4j_user=os.environ.get('NEO4J_USER',    'neo4j'),
        neo4j_password=os.environ.get('NEO4J_PASSWORD', 'password'),
        mapping=test_mapping,
        max_retries=2,
        # Aktifkan vector search:
        # index_name="vec_country",
        # node_label="Country",
    )

    engine.query("Berapa rata-rata kematian per negara?")
    engine.close()