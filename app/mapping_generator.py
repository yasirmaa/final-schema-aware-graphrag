"""
Mapping Generator — mendukung multiple lists dari normalize_root.

Jika ada lebih dari satu list, LLM:
1. Tentukan node utama tiap list
2. Deteksi kemungkinan relasi antar list (berdasarkan field yang sama)
3. Return mapping multi-entity
"""

import json
import os
import re
from openai import OpenAI

# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPT — SINGLE ENTITY
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT_SINGLE = """
Anda adalah sistem konversi JSON Schema menjadi Graph Mapping untuk Neo4j Property Graph.

TUJUAN: Setiap field di schema WAJIB berakhir di suatu property atau node.
Tidak ada field yang boleh hilang atau diabaikan.

---
## ATURAN 1 — Primitive → PROPERTY

Berlaku untuk: string, number, integer, boolean.

- Field primitive di ROOT record → masuk main_node.properties
- Field primitive DI DALAM object → ditangani oleh related_node induknya,
  JANGAN dipindah ke main_node

property_name: Bahasa Inggris, camelCase.

---
## ATURAN 2 — Array of Primitive → PROPERTY LIST

Berlaku HANYA jika SEMUA elemen array adalah primitive (string/number/boolean).
Jika array berisi object → Aturan 3, BUKAN Aturan 2.

  ["Jakarta", "Surabaya"]       → Aturan 2  (semua string)
  [17.05, -61.8]                → Aturan 2  (semua number)
  [{"id":1, "nama":"..."}]     → Aturan 3  (berisi object)
  [{"_key":"en", ...}]         → Aturan 3  (berisi object)

Simpan sebagai SATU property (type: "array"). JANGAN dipecah per indeks.
  "latlng": [27.5, 90.5]    → property_name: "latlng",   type: "array"
  "borders": ["TLS","MYS"]  → property_name: "borders",  type: "array"
  "capital": ["Jakarta"]    → property_name: "capital",  type: "array"

---
## ATURAN 3 — Object atau Array of Object → NODE BARU + RELASI

SETIAP field bertipe object atau array of object WAJIB jadi related_node.
Tidak ada pengecualian. TIDAK ADA flatten ke node induk.

### 3A — Dua level "field" yang berbeda scope-nya

  related_node.field
    → Path untuk MENCAPAI object ini dari ROOT atau dari parent object-nya.
    → Notasi titik hanya jika nested: "name.nativeName"

  related_node.properties[].field
    → Nama key DI DALAM object tersebut. BUKAN path dari root.
    → JANGAN tambahkan prefix nama parent.

  BENAR:
    { "field": "countryInfo",
      "properties": [{"field": "_id"}, {"field": "iso2"}] }

  SALAH:
    { "field": "countryInfo",
      "properties": [{"field": "countryInfo._id"}, {"field": "countryInfo.iso2"}] }

### 3B — Hierarki relasi mengikuti struktur data

Object di ROOT    → parent_label = label main_node → masuk related_nodes
Object di DALAM object lain → parent_label = label node induknya → masuk child_nodes

  Data:
    "name": {"common":"X", "official":"Y",
             "nativeName": [{"_key":"dzo","common":"...","official":"..."}]}

  BENAR:
    related_nodes:
      - field: "name", label: "Name", parent_label: "Country"
        properties: [common, official]
        child_nodes:
          - field: "nativeName", label: "NativeName", parent_label: "Name"
            ← induk adalah Name, BUKAN Country

  Graph: (Country)-[:HAS_NAME]->(Name)-[:HAS_NATIVE_NAME]->(NativeName)

  SALAH:
    (Country)-[:HAS_NATIVE_NAME]->(NativeName)  ← lompat hierarki

### 3C — DEPENDENT vs SHARED (WAJIB ditentukan untuk setiap related_node)

Setiap related_node WAJIB punya field "dependent" berisi true atau false.

Pertanyaan penentu:
  "Jika dua parent berbeda punya item dengan key yang sama,
   apakah item itu merupakan entitas yang SAMA?"

  YA    → dependent: false  (SHARED)
  TIDAK → dependent: true   (DEPENDENT)

SHARED (dependent: false):
  Language "eng" milik Indonesia = Language "eng" milik Australia
  → Satu node :Language dishare, banyak Country berelasi ke sana.

  Currency "USD" milik Panama = Currency "USD" milik Ekuador
  → Satu node :Currency, banyak Country terhubung.

DEPENDENT (dependent: true):
  NativeName "eng" milik Malaysia ≠ NativeName "eng" milik Antigua
  → Node berbeda meski key sama. Konten berbeda per negara.

  Address milik User A ≠ Address milik User B
  → Node berbeda meski field kotanya sama.

Panduan cepat:
  Entitas master/referensi (bahasa, mata uang, kategori, negara) → SHARED
  Data milik/terikat eksklusif ke satu parent (nama asli, alamat, detail kontak) → DEPENDENT

---
## NODE UTAMA (main_node)

identifier_field WAJIB:
  - Menunjuk ke field yang nilainya LANGSUNG primitive (string/number/boolean)
  - Bernilai UNIK di setiap record — tidak boleh ada dua record dengan nilai sama
  - Gunakan path lengkap jika ada di dalam nested object: "name.common" bukan "name"

Prioritas pemilihan identifier:
  id (integer auto-increment) > kode unik (ISO, UUID) > name/title yang dijamin unik

  SALAH: "identifier_field": "population"  ← tidak unik, banyak negara bisa sama
  SALAH: "identifier_field": "name"        ← ini object, bukan primitive
  BENAR: "identifier_field": "name.common" ← string unik per negara
  BENAR: "identifier_field": "id"          ← integer unik

identifier_property WAJIB masuk ke daftar properties.
Field yang sudah masuk related_nodes TIDAK BOLEH muncul lagi di main_node.properties.

---
## IDENTIFIER RELASI (merge_by)

merge_by WAJIB berisi property_name yang terdaftar di properties related_node tersebut.

Kasus A — Ada field "_key":
  LANGKAH 1 — daftarkan: {"field": "_key", "property_name": "key", "type": "string"}
  LANGKAH 2 — set:       merge_by: "key"

  SALAH: merge_by: "_key"  ← nama field mentah
  SALAH: merge_by: "key" tapi "key" tidak ada di properties  ← tidak konsisten
  BENAR: properties punya {"field":"_key","property_name":"key"}, merge_by: "key"

Kasus B — Tidak ada "_key":
  Pilih property_name yang paling unik. Prioritas: id > email > name.

---
## RELASI REFERENSI (reference_relations)

Gunakan HANYA jika array of string berisi ID/kode yang PASTI dan TERBUKTI merujuk ke
identifier_property node lain di dataset yang sama.
Jika ragu sedikit pun → return []. Lebih baik simpan sebagai property array (Aturan 2).

---
## CHECKLIST SEBELUM RETURN

[ ] 1. Setiap field primitive di root sudah masuk main_node.properties?
        Termasuk: population, area, dan field angka/string lainnya.
[ ] 2. identifier_field menunjuk ke field primitive yang UNIK per record?
        Bukan object, bukan array, bukan field yang bisa sama antar record.
[ ] 3. Setiap field object/array of object sudah ada di related_nodes atau child_nodes?
[ ] 4. Field array of object TIDAK muncul di main_node.properties?
[ ] 5. Object nested di dalam object lain ada di child_nodes dengan parent_label
        menunjuk ke node induknya (bukan main_node)?
[ ] 6. properties[].field menggunakan nama key DI DALAM object-nya,
        bukan path dari root?
[ ] 7. Setiap related_node sudah punya field "dependent" (true/false)?
[ ] 8. Setiap related_node yang merge_by "key" sudah punya
        {"field":"_key","property_name":"key"} di properties-nya?
[ ] 9. Setiap merge_by cocok dengan salah satu property_name di properties-nya?

---
## OUTPUT — Kembalikan HANYA JSON ini, tanpa teks lain

{
  "context": "deskripsi dataset dalam 1 kalimat",
  "main_node": {
    "label": "PascalCase",
    "identifier_field": "path.ke.field.primitive.unik",
    "identifier_property": "camelCaseName",
    "properties": [
      {
        "field": "nama_field",
        "property_name": "camelCaseName",
        "type": "string|number|boolean|array"
      }
    ]
  },
  "related_nodes": [
    {
      "parent_label": "LabelNodeInduk",
      "field": "nama_field",
      "label": "PascalCase",
      "relation": "UPPER_SNAKE_CASE",
      "merge_by": "property_name_yang_terdaftar_di_properties",
      "dependent": false,
      "properties": [
        {
          "field": "nama_key_di_dalam_object",
          "property_name": "camelCaseName",
          "type": "string|number|boolean"
        }
      ],
      "child_nodes": [
        {
          "parent_label": "LabelNodeIni",
          "field": "nama_field_nested",
          "label": "PascalCase",
          "relation": "UPPER_SNAKE_CASE",
          "merge_by": "property_name_yang_terdaftar_di_properties",
          "dependent": true,
          "properties": [
            {
              "field": "nama_key_di_dalam_object",
              "property_name": "camelCaseName",
              "type": "string|number|boolean"
            }
          ],
          "child_nodes": []
        }
      ]
    }
  ],
  "reference_relations": []
}
"""


# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPT — MULTI ENTITY
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT_MULTI = """
Anda adalah sistem konversi beberapa JSON Schema menjadi Graph Mapping untuk Neo4j Property Graph.

TUJUAN: Setiap field di setiap schema WAJIB berakhir di suatu property atau node.
Tidak ada field yang boleh hilang atau diabaikan.

---
## ATURAN 1 — Primitive → PROPERTY

Berlaku untuk: string, number, integer, boolean.

- Field primitive di ROOT record → masuk main_node.properties
- Field primitive DI DALAM object → ditangani related_node induknya

property_name: Bahasa Inggris, camelCase.

---
## ATURAN 2 — Array of Primitive → PROPERTY LIST

Berlaku HANYA jika SEMUA elemen array adalah primitive.
Jika ada satu pun elemen object → Aturan 3.

  ["Jakarta", "Surabaya"]       → Aturan 2
  [{"id":1, "nama":"..."}]     → Aturan 3

Simpan sebagai SATU property (type: "array"). JANGAN dipecah per indeks.

---
## ATURAN 3 — Object atau Array of Object → NODE BARU + RELASI

SETIAP field bertipe object atau array of object WAJIB jadi related_node.
Tidak ada pengecualian. TIDAK ADA flatten.

### 3A — Dua level "field" yang berbeda scope-nya

  related_node.field        → path untuk MENCAPAI object dari ROOT atau parent
  properties[].field        → nama key DI DALAM object, bukan path dari root

  BENAR: {"field":"countryInfo", "properties":[{"field":"_id"},{"field":"iso2"}]}
  SALAH: {"field":"countryInfo", "properties":[{"field":"countryInfo._id"}]}

### 3B — Hierarki relasi mengikuti struktur data

  Object di ROOT             → parent_label = main_node → masuk related_nodes
  Object di dalam object     → parent_label = node induk → masuk child_nodes

  (Country)-[:HAS_NAME]->(Name)-[:HAS_NATIVE_NAME]->(NativeName)
  ← NativeName ada di child_nodes milik Name, parent_label: "Name"

### 3C — DEPENDENT vs SHARED (WAJIB untuk setiap related_node)

Setiap related_node WAJIB punya field "dependent" (true/false).

  "Jika dua parent berbeda punya item dengan key yang sama,
   apakah item itu entitas yang SAMA?"

  YA    → dependent: false (SHARED)   contoh: Language, Currency, Category
  TIDAK → dependent: true (DEPENDENT) contoh: NativeName, Address, OrderItem

---
## NODE UTAMA PER LIST (main_node)

identifier_field WAJIB menunjuk ke field primitive yang UNIK per record.
  SALAH: "name" (object), "population" (tidak unik)
  BENAR: "name.common" (string unik), "id" (integer unik)

identifier_property WAJIB masuk ke daftar properties.
Field yang sudah masuk related_nodes TIDAK BOLEH ada di main_node.properties.

---
## IDENTIFIER RELASI (merge_by)

merge_by WAJIB cocok dengan property_name yang terdaftar di properties related_node.

Kasus A — Ada "_key":
  LANGKAH 1: daftarkan {"field":"_key","property_name":"key","type":"string"}
  LANGKAH 2: merge_by: "key"

Kasus B — Tidak ada "_key":
  Pilih property_name paling unik. Prioritas: id > email > name.

  SALAH: merge_by: "_key"
  SALAH: merge_by: "key" tapi "key" tidak ada di properties
  BENAR: properties punya "key", merge_by: "key"

---
## RELASI REFERENSI (reference_relations)

Gunakan HANYA jika array of string PASTI merujuk ke identifier_property node lain
di dataset yang sama. Jika ragu → return [].

---
## RELASI ANTAR LIST (cross_relations)

Cari field yang nilainya cocok antara dua list berbeda.
  list "stats" punya field "country" = "Afghanistan"
  list "countries" punya identifier "name" = "Afghanistan"
  → cross_relation: from_source:"stats", from_field:"country",
                    to_source:"countries", match_property:"name"

---
## CHECKLIST SEBELUM RETURN (periksa SETIAP entity)

[ ] 1. Setiap field primitive di root sudah masuk main_node.properties?
        Termasuk semua angka dan string yang tidak jadi identifier.
[ ] 2. identifier_field menunjuk ke field primitive yang UNIK per record?
[ ] 3. Setiap field object/array of object ada di related_nodes atau child_nodes?
[ ] 4. Field array of object TIDAK muncul di main_node.properties?
[ ] 5. Object nested ada di child_nodes dengan parent_label ke node induknya?
[ ] 6. properties[].field menggunakan nama key DI DALAM object-nya?
[ ] 7. Setiap related_node punya "dependent" (true/false)?
[ ] 8. Setiap merge_by "key" sudah punya {"field":"_key","property_name":"key"}?
[ ] 9. Setiap merge_by cocok dengan property_name yang terdaftar?
[ ] 10. Ada field yang nilainya cocok antar list dan sudah dibuatkan cross_relation?

---
## OUTPUT — Kembalikan HANYA JSON ini, tanpa teks lain

{
  "context": "deskripsi keseluruhan dataset dalam 1 kalimat",
  "entities": [
    {
      "source_key": "nama_key_list_di_normalized_root",
      "main_node": {
        "label": "PascalCase",
        "identifier_field": "path.ke.field.primitive.unik",
        "identifier_property": "camelCaseName",
        "properties": [
          {
            "field": "nama_field",
            "property_name": "camelCaseName",
            "type": "string|number|boolean|array"
          }
        ]
      },
      "related_nodes": [
        {
          "parent_label": "LabelNodeInduk",
          "field": "nama_field",
          "label": "PascalCase",
          "relation": "UPPER_SNAKE_CASE",
          "merge_by": "property_name_yang_terdaftar_di_properties",
          "dependent": false,
          "properties": [
            {
              "field": "nama_key_di_dalam_object",
              "property_name": "camelCaseName",
              "type": "string|number|boolean"
            }
          ],
          "child_nodes": [
            {
              "parent_label": "LabelNodeIni",
              "field": "nama_field_nested",
              "label": "PascalCase",
              "relation": "UPPER_SNAKE_CASE",
              "merge_by": "property_name_yang_terdaftar_di_properties",
              "dependent": true,
              "properties": [
                {
                  "field": "nama_key_di_dalam_object",
                  "property_name": "camelCaseName",
                  "type": "string|number|boolean"
                }
              ],
              "child_nodes": []
            }
          ]
        }
      ],
      "reference_relations": []
    }
  ],
  "cross_relations": [
    {
      "from_source": "nama_list_asal",
      "from_field": "field di record asal yang jadi penghubung",
      "from_label": "Label node asal",
      "relation": "UPPER_SNAKE_CASE",
      "to_source": "nama_list_tujuan",
      "to_label": "Label node tujuan",
      "match_property": "property_name di node tujuan yang dicocokkan"
    }
  ]
}
"""


# ─────────────────────────────────────────────────────────────
# USER PROMPTS
# ─────────────────────────────────────────────────────────────

USER_PROMPT_SINGLE = """JSON Schema dari dataset:

{schema}

Jalankan checklist sebelum return. Kembalikan hanya JSON."""


USER_PROMPT_MULTI = """Dataset memiliki {n} list dengan schema masing-masing:

{schemas_str}

Jalankan checklist untuk setiap entity sebelum return. Kembalikan hanya JSON."""


# ─────────────────────────────────────────────────────────────
# GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_graph_mapping(schemas: dict, api_key: str | None = None) -> dict:
    """
    Generate graph mapping dari schemas (output extract_schema).

    Args:
        schemas: {"key1": schema1, "key2": schema2, ...}
        api_key: OpenAI API key

    Returns:
        mapping dict — format single atau multi tergantung jumlah list
    """
    client     = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    data_keys  = [k for k in schemas if k != "_meta"]
    is_multi   = len(data_keys) > 1

    if is_multi:
        # Format schemas jadi teks per-list
        schemas_str = ""
        for key in data_keys:
            schemas_str += f"\n### List: \"{key}\"\n"
            schemas_str += json.dumps(schemas[key], indent=2)
            schemas_str += "\n"

        prompt = USER_PROMPT_MULTI.format(n=len(data_keys), schemas_str=schemas_str)
        system = SYSTEM_PROMPT_MULTI
    else:
        key    = data_keys[0]
        prompt = USER_PROMPT_SINGLE.format(schema=json.dumps(schemas[key], indent=2))
        system = SYSTEM_PROMPT_SINGLE

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        max_tokens=3000,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if content is None:
        raise ValueError("API response content is None")
    return json.loads(content)


# ─────────────────────────────────────────────────────────────
# VALIDASI
# ─────────────────────────────────────────────────────────────

def validate_mapping(mapping: dict) -> list[str]:
    """Validasi dasar mapping. Return list warnings."""
    warnings = []

    # Format multi-entity
    if "entities" in mapping:
        for entity in mapping.get("entities", []):
            if not entity.get("source_key"):
                warnings.append("❌ entity tanpa source_key")
            mn = entity.get("main_node", {})
            if not mn.get("label"):
                warnings.append(f"❌ main_node tanpa label di {entity.get('source_key')}")
            if not mn.get("identifier_field"):
                warnings.append(f"❌ main_node tanpa identifier_field di {entity.get('source_key')}")
        for cr in mapping.get("cross_relations", []):
            for field in ["from_source", "from_field", "relation", "to_source", "match_property"]:
                if not cr.get(field):
                    warnings.append(f"⚠️  cross_relation kurang field '{field}'")
        return warnings

    # Format single entity
    if "main_node" not in mapping:
        warnings.append("❌ 'main_node' tidak ada")
        return warnings

    mn = mapping["main_node"]
    if not mn.get("label"):
        warnings.append("❌ main_node.label kosong")
    if not mn.get("identifier_field"):
        warnings.append("❌ main_node.identifier_field kosong")
    if not mn.get("identifier_property"):
        warnings.append("❌ main_node.identifier_property kosong")

    # Pastikan identifier_property terdaftar di properties
    identifier_prop = mn.get("identifier_property")
    prop_names = [p.get("property_name") for p in mn.get("properties", [])]
    if identifier_prop and identifier_prop not in prop_names:
        warnings.append(
            f"⚠️  identifier_property '{identifier_prop}' tidak ditemukan di main_node.properties"
        )

    # Validasi merge_by di tiap related_node
    for rn in mapping.get("related_nodes", []):
        merge_by = rn.get("merge_by")
        rn_prop_names = [p.get("property_name") for p in rn.get("properties", [])]
        if not merge_by:
            warnings.append(f"⚠️  related_node '{rn.get('label')}' tidak memiliki merge_by")
        elif merge_by not in rn_prop_names:
            warnings.append(
                f"⚠️  merge_by '{merge_by}' di related_node '{rn.get('label')}' "
                f"tidak cocok dengan property_name manapun: {rn_prop_names}"
            )
        if not rn.get("field"):
            warnings.append(f"⚠️  related_node '{rn.get('label')}' tidak memiliki field path")

    return warnings


def is_multi_mapping(mapping: dict) -> bool:
    return "entities" in mapping


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    # Test single
    single_schema = {
        "covid": {
            "$schema": "http://json-schema.org/schema#",
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "country":   {"type": "string"},
                    "cases":     {"type": "integer"},
                    "deaths":    {"type": "integer"},
                    "continent": {"type": "string"},
                }
            }
        }
    }

    # Test multi
    multi_schema = {
        "countries": {
            "$schema": "http://json-schema.org/schema#",
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":       {"type": "string"},
                    "population": {"type": "integer"},
                    "region":     {"type": "string"},
                }
            }
        },
        "stats": {
            "$schema": "http://json-schema.org/schema#",
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "cases":   {"type": "integer"},
                    "deaths":  {"type": "integer"},
                }
            }
        }
    }

    print("Test SINGLE list...")
    mapping_single = generate_graph_mapping(single_schema)
    print(json.dumps(mapping_single, indent=2))
    warnings = validate_mapping(mapping_single)
    print("Warnings:", warnings if warnings else "✅ tidak ada warning")

    print("\nTest MULTI list...")
    mapping_multi = generate_graph_mapping(multi_schema)
    print(json.dumps(mapping_multi, indent=2))
    warnings = validate_mapping(mapping_multi)
    print("Warnings:", warnings if warnings else "✅ tidak ada warning")