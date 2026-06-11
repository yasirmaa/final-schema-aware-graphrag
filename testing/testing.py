"""
testing.py
Graph RAG — Integration test script untuk system Graph RAG (dengan vector).

Menguji full pipeline:
  1. Upload JSON dataset
  2. Process (normalize + mapping + build graph)
  3. Query (NL2Cypher + Adaptive Retrieval)
  4. Get dataset info
  5. List datasets
  6. Delete dataset

Usage:
    python testing.py <path_to_json_file>
    python testing.py ../data_1/negara.json
    python testing.py ../data_1/negara.json --skip-queries
    python testing.py --dataset-id abc123
    python testing.py ../data_1/negara.json --delete-after
    python testing.py --list-datasets
"""

import sys
import json
import argparse
import time
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000/api/v1"

QUESTIONS = [
    "FoodLab Drink ada di kavling nomer berapa",
    # countries.json
    # "Apa ibu kota resmi dari negara Italia?",
    # "Mata uang apa yang digunakan oleh Bhutan, dan apa simbolnya?",
    # "Negara apa saja yang berbatasan langsung dengan Laos?",
    # "Berapa luas wilayah Australia dalam km²?",
    # "Berapa total populasi gabungan semua negara yang berada di region Oceania?",
    # "Negara mana yang memiliki luas wilayah terkecil dari seluruh data yang tersedia?",
    # "Negara mana dengan populasi terbesar di antara negara-negara dalam region Americas?",
    # "Kira-kira kalau kita ngelihat luas wilayah sama total penduduknya, Jepang ini tergolong negara yang padat dan sumpek, atau malah kerasa luas dan sepi ya? Tolong analisis dong berdasarkan datanya.",
    # "Jika saya ingin berwisata ke Italia dan ingin membayar menggunakan mata uang yang sama di negara tetangganya, negara mana saja yang bisa saya kunjungi tanpa perlu menukar uang?",
    # "Jika dari Indonesia, lebih barat inggris atau italia? Tolong jelaskan dengan data yang ada.",
    
    # tenants.json
    # "Di kavling berapakah tenant Cibus Spesial Geprek berada?",
    # "Jam berapa tenant FoodLab Drink mulai buka dan tutup?",
    # "Berapa harga menu NASI AYAM GEPREK MOZARELLA di Cibus Spesial Geprek?",
    # "Siapa nama pemilik dari tenant Siomay In'am dan berapa nomor teleponnya?",
    # "Berapa total jumlah transaksi berhasil dari semua tenant yang terdaftar dalam data?",
    # "Tenant mana yang memiliki jumlah item menu paling banyak?",
    # "Berapa rata-rata harga seluruh menu yang tersedia di tenant Cibus Spesial Geprek?",
    # "Apakah tenant Cibus Spesial Geprek masih bisa melayani pembelian jika saya datang pada pukul 7 malam?",
    # "Apa menu paling lengkap yang dijual Jagir Catering?",
    # "Menu apa yang paling cocok untuk saya pesan di Cibus Spesial Geprek jika saya menyukai makanan pedas namun ingin pilihan yang paling terjangkau?",
    
    # news.json
    # "Siapa penulis artikel dengan judul \"GOP's Health Care Bill Would Drive Up Unintended Pregnancies, Make Abortions Unaffordable\"?",
    # "Pada tanggal berapa artikel \"Candace Parker Reveals She's Married With A Baby On The Way\" dipublikasikan?",
    # "Apa deskripsi singkat dari artikel \"Americans Don't Trust Iran To Stick To A Nuclear Deal\"?",
    # "Artikel mana yang ditulis oleh Dominique Mosbergen dan masuk ke kategori apa?",
    # "Berapa jumlah artikel per kategori dalam dataset ini?",
    # "Kategori apa yang paling banyak memiliki artikel tanpa nama penulis (authors kosong)?",
    # "Artikel-artikel apa saja yang diterbitkan pada tahun 2017, dan dari kategori apa saja?",
    # "Berikan artikel yang membahas terkait donald trump",
    # "Apakah ada artikel yang membahas kemenangan Oscar Kobe Bryant yang terasa kontroversial?",
    # "Kalau aku pengen baca artikel kesehatan, tapi nyarinya yang terbitnya sebelum tahun 2013, di data itu ada nggak opsinya?",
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


def upload_and_process(file_path: Path, rebuild_graph: bool = True, build_vectors: bool = True) -> tuple[str, dict]:
    """Upload JSON file + jalankan full pipeline ingest, return dataset_id."""
    _print_separator("UPLOAD")
    print(f"📤 Uploading: {file_path.name}")
    print(f"   rebuild_graph={rebuild_graph}, build_vectors={build_vectors}")
    
    with open(file_path, "rb") as f:
        files = {"file": (file_path.name, f, "application/json")}
        # FastAPI Form(bool) expects lowercase "true"/"false" strings
        data_form = {
            "rebuild_graph": "true" if rebuild_graph else "false",
            "build_vectors": "true" if build_vectors else "false",
        }
        r = requests.post(f"{BASE_URL}/upload", files=files, data=data_form)

    if r.status_code == 422:
            print(f"\n❌ DETAIL ERROR 422: {r.text}\n")
    r.raise_for_status()
    data = r.json()
    _print_json(data)
    print(f"\n✅ dataset_id: {data['dataset_id']}")
    print(f"   filename: {data['filename']}")
    return data["dataset_id"], data


def query_single(
    dataset_id: str,
    question: str,
    verbose: bool = True,
) -> dict:
    """Jalankan single query via NL2Cypher + Adaptive Retrieval."""
    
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
        
        search_mode = data.get('search_mode', 'N/A')
        print(f"   [Mode]   {search_mode}")
        
        cypher = data.get('cypher_query', '')
        if cypher:
            print(f"   [Cypher] {cypher[:100]}{'...' if len(cypher) > 100 else ''}")
        
        tokens = data.get('tokens', {})
        if tokens:
            print(f"   [Tokens] Total: {tokens.get('total_tokens', 0)} "
                  f"(embed: {tokens.get('embedding_tokens', 0)}, "
                  f"prompt: {tokens.get('prompt_tokens', 0)}, "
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
        print(f"  Created: {data.get('created_at')}")
        print(f"  Processed: {data.get('processed_at')}")
        print(f"  Records: {meta.get('records', 0)}")
        print(f"  Lists: {meta.get('list_count', 0)}")
        print(f"  Total records: {meta.get('total_records', 0)}")
        print(f"  Mapping Mode: {meta.get('mapping_mode', '')}")
        print(f"  Mapping Tokens: {meta.get('mapping_tokens', 0)}")
        if vec_idx := meta.get('vec_index_name'):
            print(f"  Vector Index: {vec_idx}")
        if ft_idx := meta.get('ft_index_name'):
            print(f"  Fulltext Index: {ft_idx}")
        if node_label := meta.get('node_label'):
            print(f"  Node Label: {node_label}")
    
    if mapping := data.get("mapping"):
        print(f"\nMapping keys: {', '.join(mapping.keys())[:100]}...")
    
    return data

# ═══════════════════════════════════════════════════════════════
# SAVE RESULTS
# ═══════════════════════════════════════════════════════════════

def save_results(results: list[dict], output_path: str, dataset_id: str, upload_process_data: dict | None = None):
    """Save query results ke JSON file."""
    # Hitung total tokens across all queries
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_embedding_tokens = 0
    total_tokens = 0
    
    for result in results:
        if result["status"] == "ok" and result.get("response"):
            # Handle both dict and nested Pydantic model structure
            tokens_data = result["response"].get("tokens", {})
            if isinstance(tokens_data, dict):
                tokens = tokens_data
            else:
                tokens = tokens_data.__dict__ if hasattr(tokens_data, '__dict__') else {}
            total_prompt_tokens += tokens.get("prompt_tokens", 0)
            total_completion_tokens += tokens.get("completion_tokens", 0)
            total_embedding_tokens += tokens.get("embedding_tokens", 0)
            total_tokens += tokens.get("total_tokens", 0)
    
    output = {
        "dataset_id": dataset_id,
        "mode": "Hybrid RAG",
        "upload_and_process": upload_process_data or {},
        "query_stats": {
            "total": len(results),
            "succeeded": sum(1 for r in results if r["status"] == "ok"),
            "failed": sum(1 for r in results if r["status"] == "error"),
        },
        "token_summary": {
            "total_embedding_tokens": total_embedding_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n💾 Results saved → {output_path}")
    print(f"\n📊 Token Summary:")
    print(f"   Total tokens: {total_tokens}")
    print(f"   Embedding tokens: {total_embedding_tokens}")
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
        help="(Deprecated) Processing now runs automatically during upload"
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

    # ── Validate args ──────────────────────────────────────────
    if not args.dataset_id and not args.file:
        print("❌ Provide a JSON file path or --dataset-id.")
        print("   Usage: python testing.py ../data_1/negara.json")
        print("          python testing.py --list-datasets")
        sys.exit(1)

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"❌ File not found: {file_path}")
            sys.exit(1)

    # ── Health check ───────────────────────────────────────────
    if not health_check():
        sys.exit(1)

    upload_process_data = None
    
    # ── Upload (includes full pipeline) ───────────────────────
    if args.dataset_id:
        dataset_id = args.dataset_id
        print(f"\n♻️  Reusing dataset_id: {dataset_id}")
    else:
        print("\n⏳ Uploading and processing dataset (normalize + mapping + graph + embed)...")
        print("   This may take a few minutes depending on data size...")
        
        # Upload endpoint otomatis menjalankan full pipeline secara synchronous
        dataset_id, upload_process_data = upload_and_process(
            file_path,  # type: ignore
            rebuild_graph=True,
            build_vectors=True,
        )
        
        # Convert upload response to dict if it's not already
        if upload_process_data and not isinstance(upload_process_data, dict):
            # Handle Pydantic model to dict conversion
            upload_process_data = json.loads(json.dumps(upload_process_data, default=str))
        
        # Get processed response to check status
        try:
            info = get_dataset_info(dataset_id)
            status = info.get("status")
            if status == "processed":
                print(f"✅ Dataset uploaded and processed successfully.")
            elif status == "failed":
                print(f"\n❌ Upload/Process failed. Aborting.")
                sys.exit(1)
            else:
                print(f"⚠️  Dataset status: {status}")
        except Exception as e:
            print(f"⚠️  Could not verify dataset status: {e}")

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
        if args.output:
            output_path = args.output
        else:
            # ensure results dir exists and prefix filename with timestamp
            ts = time.strftime('%Y%m%d_%H%M%S')
            results_dir = Path("results")
            results_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(results_dir / f"{ts}_{dataset_id}.json")

        save_results(results, output_path, dataset_id, upload_process_data)
    else:
        print("\n⏭️  Queries skipped.")

    print(f"\n✅ Done. dataset_id={dataset_id}\n")


if __name__ == "__main__":
    main()
