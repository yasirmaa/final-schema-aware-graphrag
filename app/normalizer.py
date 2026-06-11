"""
Normalizer v3 — normalize_root mengembalikan SEMUA list terpisah
sehingga tidak ada data yang diabaikan.

Return type normalize_root:
  {
    "source_key_1": [record, record, ...],
    "source_key_2": [record, record, ...],
    "_meta": { warnings, extra_fields, ... }
  }
"""

import json
from genson import SchemaBuilder


# ─────────────────────────────────────────────────────────────
# CORE: deteksi pola & normalisasi field
# ─────────────────────────────────────────────────────────────

def is_dict_pattern(obj: dict) -> bool:
    """
    Dict di mana semua value adalah dict dengan key serupa.
    Contoh: {"XCD": {"name": "...", "symbol": "..."}}
    """
    if not isinstance(obj, dict) or len(obj) == 0:
        return False
    values = list(obj.values())
    if not all(isinstance(v, dict) for v in values):
        return False
    if len(values) > 1:
        key_sets    = [set(v.keys()) for v in values]
        common_keys = key_sets[0].intersection(*key_sets[1:])
        all_keys    = key_sets[0].union(*key_sets[1:])
        if len(all_keys) == 0 or len(common_keys) / len(all_keys) < 0.5:
            return False
    return True


def is_primitive_dict_pattern(obj: dict) -> bool:
    """
    Dict di mana semua value primitive dan key pendek.
    Contoh: {"eng": "English", "dzo": "Dzongkha"}
    """
    if not isinstance(obj, dict) or len(obj) == 0:
        return False
    values = list(obj.values())
    if not all(isinstance(v, (str, int, float, bool)) for v in values):
        return False
    if len(set(type(v) for v in values)) > 1:
        return False
    if not all(len(k) <= 5 for k in obj.keys()):
        return False
    return True


def normalize_dict_pattern(obj: dict, key_field: str = "_key") -> list:
    return [{key_field: k, **v} for k, v in obj.items()]


def normalize_primitive_dict_pattern(obj: dict, key_field="_key", value_field="_value") -> list:
    return [{key_field: k, value_field: v} for k, v in obj.items()]


def normalize_json_record(record, depth=0, max_depth=10):
    """Rekursif normalisasi satu record."""
    if depth > max_depth:
        return record
    if isinstance(record, dict):
        normalized = {}
        for key, value in record.items():
            if isinstance(value, dict) and is_dict_pattern(value):
                normalized[key] = [
                    normalize_json_record(item, depth + 1)
                    for item in normalize_dict_pattern(value)
                ]
            elif isinstance(value, dict) and is_primitive_dict_pattern(value):
                normalized[key] = normalize_primitive_dict_pattern(value)
            else:
                normalized[key] = normalize_json_record(value, depth + 1)
        return normalized
    elif isinstance(record, list):
        return [normalize_json_record(item, depth + 1) for item in record]
    return record


# ─────────────────────────────────────────────────────────────
# HELPER: normalisasi satu list
# ─────────────────────────────────────────────────────────────

def _normalize_list(records: list, source_key: str, warnings: list) -> list:
    """
    Normalisasi list of records.
    - Filter item non-dict (warn jika ada)
    - Wrap primitive jadi {"value": ...}
    - Normalisasi tiap dict record
    """
    dict_items = [r for r in records if isinstance(r, dict)]
    non_dict   = [r for r in records if not isinstance(r, dict)]

    if non_dict and not dict_items:
        # Semua primitive → wrap
        warnings.append(
            f"'{source_key}': semua item primitive, di-wrap jadi {{\"value\": item}}."
        )
        dict_items = [{"value": v} for v in non_dict]
    elif non_dict:
        warnings.append(
            f"'{source_key}': {len(non_dict)} item non-dict diabaikan."
        )

    return [normalize_json_record(r) for r in dict_items]


# ─────────────────────────────────────────────────────────────
# ROOT NORMALIZATION (v3)
# ─────────────────────────────────────────────────────────────

def normalize_root(raw_data) -> dict:
    """
    Normalisasi root JSON ke dict of normalized lists.

    Return format:
    {
        "key1": [record, record, ...],   ← list utama (atau "data" jika input list)
        "key2": [record, record, ...],   ← list kedua jika ada
        "_meta": {
            "warnings": [...],
            "extra_fields": {...},       ← field non-list dari wrapper dict
            "total_lists": int,
            "total_records": int,
        }
    }

    Menangani:
    1. list of dict     → {"data": [...]}
    2. list of string   → {"data": [{"value":"..."}]}
    3. list mixed       → filter dict, warn sisanya
    4. dict + 1 list    → {"key": [...]}
    5. dict + N list    → {"key1": [...], "key2": [...]}  ← SEMUA dipertahankan
    6. dict + meta      → extra_fields di _meta
    7. single object    → {"data": [object]}
    """
    warnings     = []
    extra_fields = {}
    result       = {}

    # ── Case 1/2/3: Input adalah list ────────────────────────
    if isinstance(raw_data, list):
        if len(raw_data) == 0:
            warnings.append("Input list kosong.")
            result["_meta"] = {
                "warnings": warnings,
                "extra_fields": {},
                "total_lists": 0,
                "total_records": 0,
            }
            return result

        result["data"] = _normalize_list(raw_data, "data", warnings)

        result["_meta"] = {
            "warnings": warnings,
            "extra_fields": {},
            "total_lists": 1,
            "total_records": len(result["data"]),
        }
        return result

    # ── Case 4/5/6: Input adalah dict ────────────────────────
    if isinstance(raw_data, dict):
        list_keys  = [k for k, v in raw_data.items() if isinstance(v, list)]
        extra_keys = [k for k, v in raw_data.items() if not isinstance(v, list)]

        # Simpan field non-list sebagai extra_fields (metadata)
        if extra_keys:
            extra_fields = {k: raw_data[k] for k in extra_keys}
            warnings.append(
                f"Field non-list {extra_keys} disimpan di _meta.extra_fields."
            )

        if not list_keys:
            # Case 7: Dict murni tanpa list → single object
            warnings.append("Input single object dict, dibungkus jadi list.")
            result["data"] = [normalize_json_record(raw_data)]
            result["_meta"] = {
                "warnings": warnings,
                "extra_fields": {},
                "total_lists": 1,
                "total_records": 1,
            }
            return result

        # Case 4 atau 5: proses SEMUA list, tidak ada yang diabaikan
        total_records = 0
        for key in list_keys:
            records = raw_data[key]
            if len(records) == 0:
                warnings.append(f"'{key}': list kosong, dilewati.")
                continue
            normalized = _normalize_list(records, key, warnings)
            result[key] = normalized
            total_records += len(normalized)

        if not any(k for k in result if not k.startswith("_")):
            warnings.append("Semua list kosong atau tidak valid.")

        result["_meta"] = {
            "warnings": warnings,
            "extra_fields": extra_fields,
            "total_lists": len(list_keys),
            "total_records": total_records,
        }
        return result

    # ── Fallback ──────────────────────────────────────────────
    warnings.append(f"Tipe tidak dikenal: {type(raw_data).__name__}, dibungkus.")
    result["data"] = [{"value": raw_data}]
    result["_meta"] = {
        "warnings": warnings,
        "extra_fields": {},
        "total_lists": 1,
        "total_records": 1,
    }
    return result


# ─────────────────────────────────────────────────────────────
# SCHEMA EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_schema(normalized_root: dict) -> dict:
    """
    Ekstrak schema dari tiap list dalam normalized_root.

    Return:
    {
        "key1": { JSON Schema },
        "key2": { JSON Schema },
    }
    """
    schemas = {}
    for key, records in normalized_root.items():
        if key == "_meta" or not isinstance(records, list) or len(records) == 0:
            continue
        builder = SchemaBuilder()
        builder.add_object(records)
        schemas[key] = builder.to_schema()
    return schemas


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

def process(raw_data, save_dir=None) -> tuple[dict, dict]:
    """
    Pipeline lengkap: raw JSON → normalized_root + schemas

    Args:
        raw_data: Raw JSON data (dict or list)
        save_dir: Optional directory to save normalized_root.json (for inspection)

    Returns:
        (normalized_root, schemas)
        normalized_root["key"]   → list of normalized records
        normalized_root["_meta"] → warnings, extra_fields, stats
        schemas["key"]           → JSON Schema per list
    """
    normalized_root = normalize_root(raw_data)
    
    schemas         = extract_schema(normalized_root)
    
    # Optional: Save normalized output untuk inspection dan schema validation    
    if save_dir:
        from pathlib import Path
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        output_file = save_dir / "normalized.json"
        schemas_file = save_dir / "schemas.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(normalized_root, f, indent=2, ensure_ascii=False)
        with open(schemas_file, "w", encoding="utf-8") as f:
            json.dump(schemas, f, indent=2, ensure_ascii=False)
        print(f"  💾 Normalized output saved → {output_file}")
        print(f"  💾 Schemas saved → {schemas_file}")
    return normalized_root, schemas


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    test_cases = {
        "plain_list": [
            {"country": "AF", "cases": 234174},
            {"country": "AL", "cases": 334863},
        ],
        "wrapper_one_list": {
            "covid_data": [
                {"country": "AF", "cases": 234174},
                {"country": "AL", "cases": 334863},
            ]
        },
        "wrapper_two_lists": {
            "countries": [{"name": "AF", "pop": 40000000}, {"name": "AL", "pop": 2800000}],
            "stats":     [{"country": "AF", "cases": 234174}, {"country": "AL", "cases": 334863}],
        },
        "meta_plus_list": {
            "source": "WHO",
            "year":   2024,
            "data":   [{"country": "AF", "cases": 234174}],
        },
        "single_object":       {"country": "AF", "cases": 234174},
        "array_of_primitives": ["Afghanistan", "Albania"],
        "mixed_list":          [{"country": "AF"}, "string", 123],
        "empty_list":          [],
        "nested_dict_pattern": [
            {
                "country":    "BT",
                "currencies": {
                    "BTN": {"name": "Ngultrum",     "symbol": "Nu."},
                    "INR": {"name": "Indian Rupee", "symbol": "₹"},
                },
                "languages": {"dzo": "Dzongkha"},
            }
        ],
        "three_lists": {
            "countries": [{"name": "AF"}, {"name": "AL"}],
            "stats":     [{"country": "AF", "cases": 234174}],
            "regions":   [{"name": "Asia"}, {"name": "Europe"}],
        },
    }

    print("=" * 65)
    for name, data in test_cases.items():
        normalized_root, schemas = process(data)
        meta     = normalized_root["_meta"]
        data_keys = [k for k in normalized_root if k != "_meta"]

        has_warn = bool(meta["warnings"])
        status   = "⚠️ " if has_warn else "✅"

        print(f"\n{status} {name}")
        print(f"   Lists    : {meta['total_lists']} | Records: {meta['total_records']}")

        for key in data_keys:
            records = normalized_root[key]
            print(f"   [{key}] → {len(records)} records", end="")
            if records:
                sample = json.dumps(records[0], ensure_ascii=False)
                print(f" | sample: {sample[:70]}{'...' if len(sample)>70 else ''}", end="")
            print()

        if meta["extra_fields"]:
            print(f"   Extra    : {list(meta['extra_fields'].keys())}")
        for w in meta["warnings"]:
            print(f"   ⚠️  {w}")

    print("\n" + "=" * 65)