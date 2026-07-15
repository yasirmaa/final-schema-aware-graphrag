"""
Graph Builder — mendukung dependent vs shared node.

Perubahan dari v4:
- _write_node_and_children: deteksi field "dependent" di rel_cfg.
  Jika dependent=True, merge key dibuat composite: "{parent_id}__{key_asli}"
  sehingga node tidak pernah salah di-share antar parent yang berbeda.
  Key asli tetap disimpan di property terpisah untuk kebutuhan query RAG.
"""

import os
from neo4j import GraphDatabase
from app.core.config import settings


# ─────────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────────

def get_field_value(record: dict, field_path: str):
    """
    Ambil nilai dari nested path.
    "name.common" → record["name"]["common"]
    "latlng[0]"   → record["latlng"][0]
    """
    if not field_path:
        return None

    if "[" in field_path:
        key, rest = field_path.split("[", 1)
        idx = int(rest.rstrip("]"))
        val = record.get(key) if isinstance(record, dict) else None
        if isinstance(val, list) and len(val) > idx:
            return val[idx]
        return None

    parts = field_path.split(".")
    val = record
    for part in parts:
        if isinstance(val, dict):
            val = val.get(part)
        else:
            return None
    return val


def is_primitive(val) -> bool:
    """True jika nilai bisa disimpan langsung sebagai property Neo4j."""
    if val is None:
        return False
    if isinstance(val, (str, int, float, bool)):
        return True
    # Array of primitive
    if isinstance(val, list):
        return all(isinstance(v, (str, int, float, bool)) for v in val)
    return False


# ─────────────────────────────────────────────────────────────
# GRAPH BUILDER
# ─────────────────────────────────────────────────────────────

class GraphBuilder:

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def clear_graph(self):
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            s.run("MATCH (n) DETACH DELETE n")
        print("🗑️  Graph dikosongkan.")

    # ── Entry point ───────────────────────────────────────────

    def build(self, normalized_data, mapping: dict, clear_first: bool = False):
            if clear_first:
                self.clear_graph()

            if "entities" in mapping:
                # Mode Multi-Entity berjalan seperti biasa
                self._build_multi(normalized_data, mapping)
            else:
                # Mode Single-Entity
                # Jika normalized_data berupa dict tunggal (seperti objek Response API), 
                # kita bungkus ke dalam list agar fungsi internal _write_record bisa mengiterasinya.
                if isinstance(normalized_data, dict):
                    records = [normalized_data]
                else:
                    records = normalized_data

                if not records:
                    print("⚠️  Tidak ada data untuk diproses.")
                    return

                self._build_single(records, mapping)

            self._print_summary()

    # ── SINGLE entity ─────────────────────────────────────────

    def _build_single(self, records: list, mapping: dict):
        main_cfg = mapping["main_node"]
        rel_cfgs = mapping.get("related_nodes", [])
        ref_cfgs = mapping.get("reference_relations", [])

        print(f"📥 Build node (:{main_cfg['label']}) dari {len(records)} records...")

        ok, err = 0, 0
        for i, record in enumerate(records):
            try:
                with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                    s.execute_write(self._write_record, record, main_cfg, rel_cfgs)
                ok += 1
            except Exception as e:
                print(f"  ⚠️  Record {i} error: {e}")
                err += 1

        print(f"  ✔ {ok} berhasil, {err} error")

        if ref_cfgs:
            print("🔗 Membuat reference relations...")
            for record in records:
                try:
                    with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                        s.execute_write(self._write_reference, record, main_cfg, ref_cfgs)
                except Exception as e:
                    print(f"  ⚠️  Ref error: {e}")

        print("✅ Selesai.")

    # ── MULTI entity ──────────────────────────────────────────

    def _build_multi(self, normalized_root: dict, mapping: dict):
        for entity_cfg in mapping.get("entities", []):
            source_key = entity_cfg["source_key"]
            records    = normalized_root.get(source_key, [])
            if not records:
                print(f"⚠️  '{source_key}' tidak ditemukan, dilewati.")
                continue

            main_cfg = entity_cfg["main_node"]
            rel_cfgs = entity_cfg.get("related_nodes", [])
            ref_cfgs = entity_cfg.get("reference_relations", [])

            print(f"📥 Build (:{main_cfg['label']}) dari '{source_key}' — {len(records)} records...")

            ok, err = 0, 0
            for i, record in enumerate(records):
                try:
                    with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                        s.execute_write(self._write_record, record, main_cfg, rel_cfgs)
                    ok += 1
                except Exception as e:
                    print(f"  ⚠️  Record {i} error: {e}")
                    err += 1
            print(f"  ✔ {ok} berhasil, {err} error")

            if ref_cfgs:
                for record in records:
                    try:
                        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                            s.execute_write(self._write_reference, record, main_cfg, ref_cfgs)
                    except Exception as e:
                        print(f"  ⚠️  Ref error: {e}")

        cross_cfgs = mapping.get("cross_relations", [])
        if cross_cfgs:
            print("🔗 Membuat cross-relations antar entity...")
            for cr in cross_cfgs:
                records = normalized_root.get(cr["from_source"], [])
                for record in records:
                    try:
                        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
                            s.execute_write(self._write_cross_relation, record, cr)
                    except Exception as e:
                        print(f"  ⚠️  Cross-relation error: {e}")

        print("✅ Selesai.")

    # ── WRITE helpers ─────────────────────────────────────────

    @staticmethod
    def _write_record(tx, record: dict, main_cfg: dict, rel_cfgs: list):
        """MERGE main node lalu rekursif ke related_nodes."""
        label    = main_cfg["label"]
        id_field = main_cfg["identifier_field"]
        id_prop  = main_cfg.get("identifier_property", "name")
        id_value = get_field_value(record, id_field)

        # Guard: id_value harus primitive
        if id_value is None:
            raise ValueError(
                f"identifier_field '{id_field}' tidak ditemukan di record."
            )
        if not is_primitive(id_value) or isinstance(id_value, list):
            raise ValueError(
                f"identifier_field '{id_field}' mengembalikan {type(id_value).__name__}, "
                f"harus berupa primitive (string/number/boolean). "
                f"Gunakan path lengkap seperti 'name.common', bukan 'name'."
            )

        # Build & MERGE main node
        props = {}
        for p in main_cfg.get("properties", []):
            val = get_field_value(record, p["field"])
            if val is None:
                continue
            if not is_primitive(val):
                # Lewati — field ini seharusnya jadi related_node
                continue
            props[p["property_name"]] = val

        # Pastikan identifier masuk props
        props[id_prop] = id_value

        set_str = ", ".join(f"n.{k} = ${k}" for k in props)
        tx.run(
            f"MERGE (n:{label} {{{id_prop}: ${id_prop}}}) SET {set_str}",
            **props,
        )

        for rel_cfg in rel_cfgs:
            GraphBuilder._write_node_and_children(
                tx,
                source_item     = record,
                rel_cfg         = rel_cfg,
                parent_label    = label,
                parent_id_prop  = id_prop,
                parent_id_value = id_value,
            )

    @staticmethod
    def _write_node_and_children(
        tx,
        source_item:     dict,
        rel_cfg:         dict,
        parent_label:    str,
        parent_id_prop:  str,
        parent_id_value,
    ):
        """
        MERGE satu related_node + relasi ke parent, lalu rekursif ke child_nodes.

        DEPENDENT vs SHARED:
          dependent=False (default):
            Node di-MERGE berdasarkan merge_value asli.
            Cocok untuk Language, Currency, Category — entitas yang bisa
            dipakai bersama oleh banyak parent.

          dependent=True:
            Node di-MERGE berdasarkan composite key:
              _mergeKey = "{parent_id_value}__{merge_value_asli}"
            Tidak akan pernah salah di-share antar parent berbeda.
            Key asli tetap disimpan sebagai property untuk query RAG.
            Cocok untuk NativeName, Address, ContactDetail, dll.

        NULL SAFETY — berlaku untuk SHARED maupun DEPENDENT:
          Jika merge_by tidak ada di r_props (field-nya null di data),
          composite key otomatis dibuat dari parent_id sehingga node
          tidak pernah salah di-MERGE dengan node milik parent lain.
          Contoh: CountryInfo dengan iso3=null untuk kapal/wilayah khusus
          tidak akan tabrakan dengan CountryInfo negara lain yang juga null.
        """
        field        = rel_cfg["field"]
        r_label      = rel_cfg["label"]
        relation     = rel_cfg["relation"]
        merge_by     = rel_cfg.get("merge_by")
        is_dependent = rel_cfg.get("dependent", False)
        r_props_cfg  = rel_cfg.get("properties", [])
        child_cfgs   = rel_cfg.get("child_nodes", [])

        # Ambil data untuk node ini
        items = get_field_value(source_item, field)
        if items is None:
            return
        if isinstance(items, dict):
            items = [items]
        elif isinstance(items, list) and items and isinstance(items[0], str):
            items = [{"_value": s} for s in items]

        for item in items:
            if not isinstance(item, dict):
                continue

            # Build properties — hanya yang primitive
            r_props = {}
            for p in r_props_cfg:
                val = get_field_value(item, p["field"])
                if val is None:
                    continue
                if not is_primitive(val):
                    # Nilai non-primitive seharusnya jadi child_node,
                    # lewati agar tidak error di Neo4j
                    continue
                r_props[p["property_name"]] = val

            if not r_props:
                # Seluruh field null — buat node penanda agar relasi
                # tetap tersimpan dan parent tidak kehilangan koneksi
                r_props = {}

            # ── Tentukan merge key dan merge value ────────────────────
            #
            # Prioritas:
            #   1. merge_by ada di r_props dan nilainya tidak None
            #      → gunakan nilai asli (SHARED) atau composite (DEPENDENT)
            #   2. merge_by tidak ada / null
            #      → SELALU gunakan composite key dari parent_id
            #        (mencegah tabrakan antar parent untuk data dengan
            #         identifier null seperti kapal, wilayah khusus, dll.)

            merge_by_value = r_props.get(merge_by) if merge_by else None

            if merge_by_value is not None and not is_dependent:
                # ── SHARED dengan identifier valid ────────────────────
                # Node bisa dishare antar parent jika key-nya sama.
                # Contoh: Language "eng", Currency "USD"
                merge_key   = merge_by
                merge_value = merge_by_value

            elif merge_by_value is not None and is_dependent:
                # ── DEPENDENT dengan identifier valid ─────────────────
                # Composite key memastikan tidak tabrakan antar parent.
                # Contoh: NativeName "eng" Malaysia vs Antigua
                merge_key   = "_mergeKey"
                merge_value = f"{parent_id_value}__{merge_by_value}"
                r_props[merge_key] = merge_value
                # Simpan key asli untuk kebutuhan query RAG
                r_props[merge_by]  = merge_by_value

            else:
                # ── Identifier null / tidak tersedia ──────────────────
                # Berlaku untuk SHARED maupun DEPENDENT.
                # Composite key dari parent_id memastikan setiap parent
                # mendapat node sendiri — tidak ada tabrakan.
                # Contoh: CountryInfo null untuk "Diamond Princess" dan
                # "MS Zaandam" tidak akan di-MERGE ke node yang sama.
                merge_key   = "_mergeKey"
                merge_value = f"{parent_id_value}__{r_label}__null"
                r_props[merge_key] = merge_value

            # SET semua property kecuali merge_key (sudah di-MERGE)
            extra_props = {k: v for k, v in r_props.items() if k != merge_key}
            params      = {f"r_{k}": v for k, v in extra_props.items()}
            params.update({"parent_id": parent_id_value, "merge_val": merge_value})

            if extra_props:
                set_clause = "SET " + ", ".join(f"m.{k} = $r_{k}" for k in extra_props) + " "
            else:
                set_clause = ""

            tx.run(
                f"MATCH (p:{parent_label} {{{parent_id_prop}: $parent_id}}) "
                f"MERGE (m:{r_label} {{{merge_key}: $merge_val}}) "
                f"{set_clause}"
                f"MERGE (p)-[:{relation}]->(m)",
                **params,
            )

            # Rekursi ke child_nodes — node ini jadi parent baru
            for child_cfg in child_cfgs:
                GraphBuilder._write_node_and_children(
                    tx,
                    source_item     = item,
                    rel_cfg         = child_cfg,
                    parent_label    = r_label,
                    parent_id_prop  = merge_key, # type: ignore
                    parent_id_value = merge_value,
                )

    @staticmethod
    def _write_reference(tx, record: dict, main_cfg: dict, ref_cfgs: list):
        label    = main_cfg["label"]
        id_field = main_cfg["identifier_field"]
        id_prop  = main_cfg.get("identifier_property", "name")
        id_value = get_field_value(record, id_field)
        if id_value is None:
            return

        for ref in ref_cfgs:
            target_label = ref["target_label"]
            relation     = ref["relation"]
            match_prop   = ref.get("match_property", "name")
            items        = record.get(ref["field"], [])
            if not isinstance(items, list):
                items = [items]

            for ref_value in items:
                if not ref_value:
                    continue
                tx.run(
                    f"MATCH (a:{label} {{{id_prop}: $src}}) "
                    f"MATCH (b:{target_label} {{{match_prop}: $tgt}}) "
                    f"MERGE (a)-[:{relation}]->(b)",
                    src=id_value, tgt=ref_value,
                )

    @staticmethod
    def _write_cross_relation(tx, record: dict, cr: dict):
        from_label = cr["from_label"]
        from_field = cr["from_field"]
        relation   = cr["relation"]
        to_label   = cr["to_label"]
        match_prop = cr.get("match_property", "name")

        ref_value = get_field_value(record, from_field)
        if ref_value is None:
            return

        for candidate in ["name", "id", "code", "country", "title"]:
            if candidate in record:
                src_prop  = candidate
                src_value = record[candidate]
                break
        else:
            return

        tx.run(
            f"MATCH (a:{from_label} {{{src_prop}: $src}}) "
            f"MATCH (b:{to_label} {{{match_prop}: $tgt}}) "
            f"MERGE (a)-[:{relation}]->(b)",
            src=src_value, tgt=ref_value,
        )

    # ── Summary ───────────────────────────────────────────────

    def _print_summary(self):
        with self.driver.session(database=settings.NEO4J_DATABASE) as s:
            nodes = list(s.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS total "
                "ORDER BY total DESC"
            ))
            rels = list(s.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS total "
                "ORDER BY total DESC"
            ))
        print("\n📊 Graph Summary:")
        print("  Nodes:")
        for r in nodes:
            print(f"    (:{r['label']}): {r['total']}")
        print("  Relations:")
        for r in rels:
            print(f"    [:{r['rel']}]: {r['total']}")


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    uri      = os.environ.get("NEO4J_URI",      "bolt://127.0.0.1:7687")
    user     = os.environ.get("NEO4J_USER",     "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")

    # ── Test: dependent vs shared node ───────────────────────
    # NativeName "eng" milik dua negara berbeda tidak boleh merger.
    # Language "eng" milik dua negara berbeda BOLEH share satu node.
    normalized_root = {
        "data": [
            {
                "name": {
                    "common": "Antigua and Barbuda",
                    "official": "Antigua and Barbuda",
                    "nativeName": [
                        {"_key": "eng", "common": "Antigua and Barbuda",
                         "official": "Antigua and Barbuda"}
                    ]
                },
                "currencies": [{"_key": "XCD", "name": "Eastern Caribbean dollar", "symbol": "$"}],
                "languages":  [{"_key": "eng", "_value": "English"}],
                "capital":    ["Saint John's"],
                "region":     "Americas",
                "subregion":  "Caribbean",
                "latlng":     [17.05, -61.8],
                "borders":    [],
                "area":       442.0,
                "population": 103603,
            },
            {
                "name": {
                    "common": "Malaysia",
                    "official": "Malaysia",
                    "nativeName": [
                        {"_key": "eng", "common": "Malaysia", "official": "Malaysia"},
                        {"_key": "msa", "common": "مليسيا",   "official": "مليسيا"},
                    ]
                },
                "currencies": [{"_key": "MYR", "name": "Malaysian ringgit", "symbol": "RM"}],
                "languages":  [
                    {"_key": "eng", "_value": "English"},
                    {"_key": "msa", "_value": "Malay"},
                ],
                "capital":    ["Kuala Lumpur"],
                "region":     "Asia",
                "subregion":  "South-Eastern Asia",
                "latlng":     [2.5, 112.5],
                "borders":    ["BRN", "IDN", "THA"],
                "area":       329613.0,
                "population": 32365999,
            },
        ]
    }

    mapping = {
        "context": "Data negara dengan nama native, mata uang, dan bahasa.",
        "main_node": {
            "label": "Country",
            "identifier_field": "name.common",
            "identifier_property": "commonName",
            "properties": [
                {"field": "name.common",   "property_name": "commonName",  "type": "string"},
                {"field": "name.official", "property_name": "officialName","type": "string"},
                {"field": "region",        "property_name": "region",      "type": "string"},
                {"field": "subregion",     "property_name": "subregion",   "type": "string"},
                {"field": "area",          "property_name": "area",        "type": "number"},
                {"field": "population",    "property_name": "population",  "type": "integer"},
                {"field": "latlng",        "property_name": "latlng",      "type": "array"},
                {"field": "borders",       "property_name": "borders",     "type": "array"},
                {"field": "capital",       "property_name": "capital",     "type": "array"},
            ]
        },
        "related_nodes": [
            {
                # NativeName: DEPENDENT — "eng" milik Antigua ≠ "eng" milik Malaysia
                "parent_label": "Country",
                "field":        "name.nativeName",
                "label":        "NativeName",
                "relation":     "HAS_NATIVE_NAME",
                "merge_by":     "key",
                "dependent":    True,
                "properties": [
                    {"field": "_key",    "property_name": "key",         "type": "string"},
                    {"field": "common",  "property_name": "commonName",  "type": "string"},
                    {"field": "official","property_name": "officialName","type": "string"},
                ],
                "child_nodes": []
            },
            {
                # Currency: SHARED — "XCD" adalah entitas yang sama di mana pun
                "parent_label": "Country",
                "field":        "currencies",
                "label":        "Currency",
                "relation":     "HAS_CURRENCY",
                "merge_by":     "key",
                "dependent":    False,
                "properties": [
                    {"field": "_key",   "property_name": "key",            "type": "string"},
                    {"field": "name",   "property_name": "currencyName",   "type": "string"},
                    {"field": "symbol", "property_name": "currencySymbol", "type": "string"},
                ],
                "child_nodes": []
            },
            {
                # Language: SHARED — "English" adalah satu entitas yang dishare
                "parent_label": "Country",
                "field":        "languages",
                "label":        "Language",
                "relation":     "HAS_LANGUAGE",
                "merge_by":     "key",
                "dependent":    False,
                "properties": [
                    {"field": "_key",    "property_name": "key",           "type": "string"},
                    {"field": "_value",  "property_name": "languageName",  "type": "string"},
                ],
                "child_nodes": []
            },
        ],
        "reference_relations": []
    }

    builder = GraphBuilder(uri, user, password)
    builder.build(normalized_root, mapping, clear_first=True)
    builder.close()

    # Hasil yang diharapkan di Neo4j:
    # (:Country): 2
    # (:NativeName): 3   ← Antigua__eng, Malaysia__eng, Malaysia__msa (tidak merge)
    # (:Currency): 2     ← XCD, MYR
    # (:Language): 2     ← eng (shared!), msa  ← bukan 3, karena eng dishare
    #
    # Relations:
    # [:HAS_NATIVE_NAME]: 3
    # [:HAS_CURRENCY]: 2
    # [:HAS_LANGUAGE]: 3   ← Antigua→eng, Malaysia→eng, Malaysia→msa
    #                         (dua negara berelasi ke node Language eng yang sama)