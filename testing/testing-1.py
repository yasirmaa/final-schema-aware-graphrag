"""
testing-1.py
Graph RAG — Integration test script untuk system Graph RAG (tanpa vector).

Menguji full pipeline:
  1. Upload JSON dataset
  2. Process (normalize + mapping + build graph)
  3. Query (NL2Cypher)
  4. Get dataset info
  5. List datasets
  6. Delete dataset

Usage:
    python testing-1.py <path_to_json_file>
    python testing-1.py ../data_1/negara.json
    python testing-1.py ../data_1/negara.json --skip-process
    python testing-1.py ../data_1/negara.json --dataset-id abc123
    python testing-1.py ../data_1/negara.json --skip-process --dataset-id abc123
    python testing-1.py ../data_1/negara.json --delete-after
"""

import sys
import json
import argparse
import time
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000/api/v1"

QUESTIONS = [
    # negara.json
    "Apa ibu kota resmi dari negara Italia?",
    # "Mata uang apa yang digunakan oleh Bhutan, dan apa simbolnya?",
    # "Negara apa saja yang berbatasan langsung dengan Laos?",
    # "Berapa luas wilayah Australia dalam km²?",
    # "Berapa total populasi gabungan semua negara yang berada di region Oceania?",
    # "Negara mana yang memiliki luas wilayah terkecil dari seluruh data yang tersedia?",
    # "Berapa jumlah negara di dataset ini yang tidak memiliki negara tetangga (borders kosong)?",
    # "Negara mana dengan populasi terbesar di antara negara-negara dalam region Americas?",
    # "Jika saya ingin berwisata ke Italia dan ingin membayar menggunakan mata uang yang sama di negara tetangganya, negara mana saja yang bisa saya kunjungi tanpa perlu menukar uang?",
    # "Apakah saya bisa menggunakan Australian Dollar jika berkunjung ke Tuvalu?",
    # "populasi antigua berapa sih?",
    # "negara mana saja yang menggunakan bahasa inggris?",
    # "apa nama mata uang antigua?"
    # "negara mana di amerika yang memiliki populasi terkecil?"
    
    # tenants.json
    # "Di kavling berapakah tenant Cibus Spesial Geprek berada?",
    # "Jam berapa tenant Dapur Sotome mulai buka dan tutup?",
    # "Berapa harga menu NASI AYAM GEPREK MOZARELLA di Cibus Spesial Geprek?",
    # "Siapa nama pemilik dari tenant Siomay In'am dan berapa nomor teleponnya?",
    # "Berapa total jumlah transaksi berhasil dari semua tenant yang terdaftar dalam data?",
    # "Tenant mana yang memiliki jumlah item menu paling banyak?",
    # "Berapa rata-rata harga seluruh menu yang tersedia di tenant Cibus Spesial Geprek?",
    # "Berapa jumlah menu yang statusnya tidak siap (isReady = 0) di seluruh tenant?",
    # "Apakah tenant Cibus Spesial Geprek masih bisa melayani pembelian jika saya datang pada pukul 19:00?",
    # "Menu apa yang paling cocok untuk saya pesan di Cibus Spesial Geprek jika saya menyukai makanan pedas namun ingin pilihan yang paling terjangkau?",

    # covid.json
    # "Berapa total kasus COVID-19 yang tercatat di Argentina?",
    # "Berapa jumlah kematian akibat COVID-19 di Afghanistan?",
    # "Berapa angka kasus per satu juta penduduk di negara Andorra?",
    # "Berada di benua manakah negara Albania menurut data COVID ini?",
    # "Berapa total kasus aktif COVID-19 dari seluruh negara yang terdaftar dalam dataset?",
    # "Negara mana yang memiliki angka kematian per satu juta penduduk (deathsPerOneMillion) tertinggi dalam dataset?",
    # "Berapa total jumlah tes COVID-19 yang dilakukan oleh negara-negara di benua Afrika dalam dataset ini?",
    # "Negara mana yang memiliki jumlah kasus aktif tertinggi dalam dataset ini?",
    # "Berdasarkan rasio kesembuhan terhadap total kasus, negara mana dalam dataset ini yang tampaknya paling berhasil menangani pandemi COVID-19?",
    # "Apakah negara dengan jumlah tes yang sangat sedikit seperti Algeria dan Western Sahara kemungkinan besar mengalami underreporting kasus dibandingkan negara dengan kapasitas testing tinggi seperti Argentina?",

    # news.json
    "Siapa nama kosmonot Rusia yang dilaporkan meninggal dunia setelah memecahkan rekor tinggal di luar angkasa selama 437 hari?",
    # "Berapa jumlah dosis vaksin booster spesifik Omicron yang telah dipesan oleh Amerika Serikat untuk musim gugur?",
    # "Di mana tepatnya jenazah petugas kebersihan berusia 63 tahun ditemukan setelah dilaporkan hilang selama empat hari?",
    # "Siapa sutradara dari film dokumenter berjudul 'Mija' yang mengangkat kompleksitas kisah anak dari imigran?",
    # "Berapa banyak berita dalam dataset tersebut yang diklasifikasikan ke dalam kategori 'WORLD NEWS', dan siapa saja penulisnya?",
    # "Sebutkan jurnalis (authors) yang menulis lebih dari satu artikel pada dataset ini beserta kategori berita yang mereka tulis!",
    # "Berapa jumlah total artikel yang diterbitkan tepat pada tanggal 21 September 2022, dan apa saja topik utama dari artikel-artikel tersebut?",
    # "Berita mana yang membahas tentang hukuman berat atau sanksi seumur hidup akibat tindakan kekerasan fisik terhadap petugas di fasilitas transportasi?",
    # "Temukan artikel yang menyoroti tentang gerakan atau kampanye untuk menentang diskriminasi di sebuah ajang olahraga internasional tingkat dunia.",
    # "Sebutkan peristiwa-peristiwa dalam berita yang berkaitan dengan ancaman cuaca ekstrem atau badai besar, serta wilayah mana saja yang terdampak.",
    # "Apa saja insiden protes atau unjuk rasa yang dilatarbelakangi oleh ketidakpuasan terhadap tokoh politik tertentu berdasarkan kumpulan berita tersebut?"
]

# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def _print_separator(title: str = "", width: int = 60):
    if title:
        pad = (width - len(title) - 2) // 2
        print(f"\n{'═' * pad} {title} {'═' * pad}")
    else:
        print("─" * width)


def _print_json(data: dict, max_depth: int = 3, current_depth: int = 0):
    """Print JSON dengan limited depth untuk readability."""
    if current_depth >= max_depth:
        print("  {...}")
        return
    print(json.dumps(data, indent=2, ensure_ascii=False)[:1500])


# ═══════════════════════════════════════════════════════════════
# API CALLS
# ═══════════════════════════════════════════════════════════════

def health_check() -> bool:
    """Check server health."""
    _print_separator("HEALTH CHECK")
    try:
        r = requests.get(f"{BASE_URL.replace('/api/v1', '')}/health", timeout=5)
        data = r.json()
        _print_json(data)
        ok = data.get("status") in ("healthy", "degraded", "ok")
        if data.get("status") == "degraded":
            print("⚠️  Service degraded — Neo4j might be unavailable.")
        return ok
    except requests.ConnectionError:
        print(f"❌ Cannot connect to {BASE_URL}. Is the server running?")
        return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False


def upload_file(file_path: Path) -> str:
    """Upload JSON file dan return dataset_id."""
    _print_separator("UPLOAD")
    print(f"📤 Uploading: {file_path.name}")
    
    with open(file_path, "rb") as f:
        files = {"file": (file_path.name, f, "application/json")}
        r = requests.post(f"{BASE_URL}/upload", files=files)

    r.raise_for_status()
    data = r.json()
    _print_json(data)
    print(f"\n✅ dataset_id: {data['dataset_id']}")
    print(f"   filename: {data['filename']}")
    print(f"   size: {data['file_size']} bytes")
    return data["dataset_id"]


def process_dataset(dataset_id: str, mapping_override: dict = None) -> dict: # type: ignore
    """Jalankan process pipeline (normalize + mapping + graph)."""
    _print_separator("PROCESS")
    print("⏳ Building knowledge graph (normalize + mapping + graph)...")
    print("   Ini bisa memakan waktu beberapa menit tergantung ukuran data...")

    start = time.time()
    
    payload = {}
    if mapping_override:
        payload["mapping_override"] = mapping_override
    
    r = requests.post(f"{BASE_URL}/process/{dataset_id}", json=payload, timeout=600)
    elapsed = time.time() - start

    if r.status_code != 200:
        print(f"\n❌ HTTP {r.status_code}")
        try:
            error_data = r.json()
            print(f"Error: {error_data}")
        except:
            print(f"Response: {r.text[:500]}")
        r.raise_for_status()
    
    data = r.json()
    _print_json(data)

    # Summary
    norm = data.get("normalize", {})
    mapp = data.get("mapping", {})
    grph = data.get("graph", {})
    
    print(f"\n📊 Process Summary ({elapsed:.1f}s):")
    print(f"   Normalize → {norm.get('status')} | {norm.get('list_count', 0)} lists | {norm.get('total_records', 0)} records")
    print(f"   Mapping   → {mapp.get('status')} | {mapp.get('mode', '')} | source={mapp.get('source', '')}")
    print(f"   Graph     → {grph.get('status')} | {grph.get('total_nodes', 0)} nodes | {grph.get('total_relationships', 0)} rels")
    print(f"   Overall   → {data.get('overall_status')} — {data.get('message')}")

    return data


def query_single(
    dataset_id: str,
    question: str,
    verbose: bool = True,
) -> dict:
    """Jalankan single query via NL2Cypher."""
    
    payload = {
        "dataset_id": dataset_id,
        "query": question,
    }

    start = time.time()
    r = requests.post(f"{BASE_URL}/query", json=payload, timeout=120)
    elapsed = time.time() - start

    r.raise_for_status()
    data = r.json()

    if verbose:
        print(f"\n❓ {question}")
        print(f"💬 {data.get('answer', '—')[:300]}")
        
        cypher = data.get('cypher_query', '')
        if cypher:
            print(f"   [Cypher] {cypher[:100]}{'...' if len(cypher) > 100 else ''}")
        
        tokens = data.get('tokens', {})
        if tokens:
            print(f"   [Tokens] Total: {tokens.get('total_tokens', 0)} "
                  f"(prompt: {tokens.get('prompt_tokens', 0)}, "
                  f"completion: {tokens.get('completion_tokens', 0)})")
        
        print(f"   [Latency] {data.get('latency_ms', elapsed*1000):.0f}ms")

    return data


def run_queries(
    dataset_id: str,
    questions: list[str],
) -> list[dict]:
    """Jalankan series of queries."""
    _print_separator(f"QUERIES")
    results = []
    failed = 0

    for idx, question in enumerate(questions, start=1):
        _print_separator(f"#{idx}/{len(questions)}")
        try:
            response = query_single(
                dataset_id=dataset_id,
                question=question,
                verbose=True,
            )
            results.append({
                "question": question,
                "status": "ok",
                "response": response
            })
        except requests.HTTPError as e:
            failed += 1
            print(f"❌ HTTP {e.response.status_code}: {e.response.text[:200]}")
            results.append({
                "question": question,
                "status": "error",
                "response": None
            })
        except Exception as e:
            failed += 1
            print(f"❌ {e}")
            results.append({
                "question": question,
                "status": "error",
                "response": None
            })

    _print_separator()
    print(f"✅ {len(questions) - failed}/{len(questions)} queries succeeded.")
    return results


def get_dataset_info(dataset_id: str) -> dict:
    """Get info dataset including metadata & mapping."""
    _print_separator("GET DATASET INFO")
    
    r = requests.get(f"{BASE_URL}/dataset/{dataset_id}")
    r.raise_for_status()
    data = r.json()
    
    print(f"Dataset ID: {data.get('dataset_id')}")
    print(f"Status: {data.get('status')}")
    print(f"Filename: {data.get('filename')}")
    
    if meta := data.get("meta"):
        print(f"\nMetadata:")
        print(f"  Created: {meta.get('created_at')}")
        print(f"  Processed: {meta.get('processed_at')}")
        norm = meta.get("normalize", {})
        if norm:
            print(f"  Lists: {norm.get('list_count')}")
            print(f"  Total records: {norm.get('total_records')}")
    
    if mapping := data.get("mapping"):
        print(f"\nMapping Mode: {mapping.get('context', 'N/A')}")
    
    return data


def list_datasets() -> dict:
    """List semua datasets yang ada."""
    _print_separator("LIST DATASETS")
    
    r = requests.get(f"{BASE_URL}/datasets")
    r.raise_for_status()
    data = r.json()
    
    datasets = data.get("datasets", [])
    print(f"Total datasets: {len(datasets)}\n")
    
    for ds in datasets:
        print(f"  • {ds.get('dataset_id')}")
        print(f"    Status: {ds.get('status')}")
        print(f"    Created: {ds.get('created_at')}")
        print()
    
    return data


def delete_dataset(dataset_id: str):
    """Delete dataset dari system."""
    _print_separator("DELETE DATASET")
    print(f"🗑️  Deleting dataset: {dataset_id}")
    
    r = requests.delete(f"{BASE_URL}/dataset/{dataset_id}")
    r.raise_for_status()
    data = r.json()
    
    _print_json(data)
    print(f"\n✅ Dataset {dataset_id} deleted.")
    return data


# ═══════════════════════════════════════════════════════════════
# SAVE RESULTS
# ═══════════════════════════════════════════════════════════════

def save_results(results: list[dict], output_path: str, dataset_id: str):
    """Save query results ke JSON file."""
    # Hitung total tokens across all queries
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    
    for result in results:
        if result["status"] == "ok" and result.get("response"):
            tokens = result["response"].get("tokens", {})
            total_prompt_tokens += tokens.get("prompt_tokens", 0)
            total_completion_tokens += tokens.get("completion_tokens", 0)
            total_tokens += tokens.get("total_tokens", 0)
    
    output = {
        "dataset_id": dataset_id,
        "total": len(results),
        "succeeded": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] == "error"),
        "token_summary": {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Results saved → {output_path}")
    print(f"\n📊 Token Summary:")
    print(f"   Total tokens: {total_tokens}")
    print(f"   Prompt tokens: {total_prompt_tokens}")
    print(f"   Completion tokens: {total_completion_tokens}")


# ═══════════════════════════════════════════════════════════════
# PARSE ARGS
# ═══════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Graph RAG — API Integration Test Script"
    )

    parser.add_argument(
        "file",
        nargs="?",
        help="Path to JSON file to upload"
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="Reuse an existing dataset_id (skips upload)"
    )
    parser.add_argument(
        "--skip-process",
        action="store_true",
        help="Skip process step (requires --dataset-id)"
    )
    parser.add_argument(
        "--skip-queries",
        action="store_true",
        help="Only upload + process, skip queries"
    )
    parser.add_argument(
        "--skip-info",
        action="store_true",
        help="Skip get dataset info"
    )
    parser.add_argument(
        "--delete-after",
        action="store_true",
        help="Delete dataset after test complete"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: results_<dataset_id>.json)"
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Run a single custom question instead of the default list"
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List all datasets and exit"
    )

    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    # ── List datasets ──────────────────────────────────────────
    if args.list_datasets:
        if not health_check():
            sys.exit(1)
        list_datasets()
        return

    # ── Validate args ──────────────────────────────────────────
    if not args.dataset_id and not args.file:
        print("❌ Provide a JSON file path or --dataset-id.")
        print("   Usage: python testing-1.py ../data_1/negara.json")
        print("          python testing-1.py --list-datasets")
        sys.exit(1)

    if args.skip_process and not args.dataset_id:
        print("❌ --skip-process requires --dataset-id.")
        sys.exit(1)

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"❌ File not found: {file_path}")
            sys.exit(1)

    # ── Health check ───────────────────────────────────────────
    if not health_check():
        sys.exit(1)

    # ── Upload ─────────────────────────────────────────────────
    if args.dataset_id:
        dataset_id = args.dataset_id
        print(f"\n♻️  Reusing dataset_id: {dataset_id}")
    else:
        dataset_id = upload_file(file_path)  # type: ignore

    # ── Process ────────────────────────────────────────────────
    if not args.skip_process:
        process_data = process_dataset(dataset_id)
        overall = process_data.get("overall_status", "")
        if overall == "failed":
            print("\n❌ Process failed. Aborting queries.")
            sys.exit(1)
        elif overall == "partial":
            print(f"\n⚠️  Process partial (graph build failed, but mapping OK)")
            print("   Queries may still work if graph already exists.")

    # ── Get dataset info ───────────────────────────────────────
    if not args.skip_info:
        try:
            get_dataset_info(dataset_id)
        except Exception as e:
            print(f"⚠️  Could not fetch dataset info: {e}")

    # ── Queries ────────────────────────────────────────────────
    if not args.skip_queries:
        questions = [args.question] if args.question else QUESTIONS

        results = run_queries(
            dataset_id=dataset_id,
            questions=questions,
        )

        # Save results
        output_path = args.output or f"results_{dataset_id}.json"
        save_results(results, output_path, dataset_id)
    else:
        print("\n⏭️  Queries skipped.")

    # ── Optional delete ────────────────────────────────────────
    if args.delete_after:
        delete_dataset(dataset_id)

    print(f"\n✅ Done. dataset_id={dataset_id}\n")


if __name__ == "__main__":
    main()
