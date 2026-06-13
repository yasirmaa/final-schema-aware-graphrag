import json
from genson import SchemaBuilder

# ── LOGIKA DETEKSI POLA (TETAP DIPERTAHANKAN 100%) ─────────────────────
def is_dict_pattern(obj: dict) -> bool:
    if not isinstance(obj, dict) or len(obj) == 0: return False
    values = list(obj.values())
    if not all(isinstance(v, dict) for v in values): return False
    if len(values) > 1:
        key_sets = [set(v.keys()) for v in values]
        common_keys = key_sets[0].intersection(*key_sets[1:])
        all_keys = key_sets[0].union(*key_sets[1:])
        if len(all_keys) == 0 or len(common_keys) / len(all_keys) < 0.5: return False
    return True

def is_primitive_dict_pattern(obj: dict) -> bool:
    if not isinstance(obj, dict) or len(obj) == 0: return False
    values = list(obj.values())
    if not all(isinstance(v, (str, int, float, bool)) for v in values): return False
    if len(set(type(v) for v in values)) > 1: return False
    if not all(len(k) <= 5 for k in obj.keys()): return False
    return True

def normalize_dict_pattern(obj: dict, key_field: str = "_key") -> list:
    return [{key_field: k, **v} for k, v in obj.items()]

def normalize_primitive_dict_pattern(obj: dict, key_field="_key", value_field="_value") -> list:
    return [{key_field: k, value_field: v} for k, v in obj.items()]

def normalize_json_record(record, depth=0, max_depth=10):
    if depth > max_depth: return record
    if isinstance(record, dict):
        normalized = {}
        for key, value in record.items():
            if isinstance(value, dict) and is_dict_pattern(value):
                normalized[key] = [normalize_json_record(item, depth + 1) for item in normalize_dict_pattern(value)]
            elif isinstance(value, dict) and is_primitive_dict_pattern(value):
                normalized[key] = normalize_primitive_dict_pattern(value)
            else:
                normalized[key] = normalize_json_record(value, depth + 1)
        return normalized
    elif isinstance(record, list):
        return [normalize_json_record(item, depth + 1) for item in record]
    return record

# ── LOGIKA BARU: ROOT NORMALIZATION (TANPA BUNGKUS "data") ─────────────────
def normalize_root(raw_data) -> dict | list:
    """
    Mengembalikan data ter-normalisasi sesuai bentuk aslinya (Lossless).
    """
    if isinstance(raw_data, list):
        if len(raw_data) == 0:
            return []
        if all(not isinstance(item, dict) for item in raw_data):
            return [{"value": item} for item in raw_data]
        return [normalize_json_record(item) for item in raw_data if isinstance(item, dict)]
        
    if isinstance(raw_data, dict):
        has_lists = any(isinstance(v, list) for v in raw_data.values())
        has_non_lists = any(not isinstance(v, list) for v in raw_data.values())
        
        # Jika murni kumpulan list (Multi-Entity dari Root)
        if has_lists and not has_non_lists:
            result = {}
            for key, v in raw_data.items():
                result[key] = [normalize_json_record(item) for item in v if isinstance(item, dict)]
            return result
        else:
            # Single Object murni (seperti objek Response API Anda), langsung return dict-nya
            return normalize_json_record(raw_data)
            
    return raw_data

def extract_schema(normalized_data) -> dict:
    """
    Ekstrak skema secara dinamis berdasarkan bentuk data hasil normalisasi.
    """
    if isinstance(normalized_data, list):
        builder = SchemaBuilder()
        builder.add_object(normalized_data)
        return builder.to_schema()
        
    if isinstance(normalized_data, dict):
        # Deteksi Multi-Entity (jika seluruh value-nya adalah list)
        is_multi = len(normalized_data) > 0 and all(isinstance(v, list) for v in normalized_data.values())
        
        if is_multi:
            schemas = {}
            for key, records in normalized_data.items():
                if len(records) == 0: continue
                builder = SchemaBuilder()
                builder.add_object(records)
                schemas[key] = builder.to_schema()
            return schemas
        else:
            # Skema objek tunggal langsung dari root
            builder = SchemaBuilder()
            builder.add_object(normalized_data)
            return builder.to_schema()
    return {}

def process(raw_data, save_dir=None) -> tuple[dict | list, dict]:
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