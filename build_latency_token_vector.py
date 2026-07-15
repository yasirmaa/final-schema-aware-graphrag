import json
from pathlib import Path


def extract_query_metrics(test_result_path: str) -> list[dict]:
    with open(test_result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    source_filename = data["upload_and_process"]["filename"]
    dataset = Path(source_filename).stem

    results = []

    for idx, item in enumerate(data["results"], start=1):
        resp = item.get("response", {})

        results.append({
            "id": f"{dataset}-{idx:03d}",
            "dataset": dataset,
            "query": resp.get("query", ""),
            "answer": resp.get("answer", ""),
            "latency_ms": resp.get("latency_ms", 0),
            "total_tokens": resp.get("tokens", {}).get("total_tokens", 0),
            "embedding_tokens": resp.get("tokens", {}).get("embedding_tokens", 0),
            "completion_tokens": resp.get("tokens", {}).get("completion_tokens", 0),
        })

    return results

if __name__ == "__main__":

    files = [
        "results/20260622_123555_edaec8f5.json",
        "results/20260622_012326_49d1a96e.json",
        "results/20260622_014909_d54a3e0a.json",
    ]

    all_rows = []

    for fp in files:
        all_rows.extend(extract_query_metrics(fp))

    with open(
        "metrics_hybrid_latency_tokens.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    print(f"Total samples: {len(all_rows)}")