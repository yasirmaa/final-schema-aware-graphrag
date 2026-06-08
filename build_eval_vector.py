import json
from pathlib import Path
from typing import Any


def normalize_contexts(contexts: Any) -> list[str]:
    """
    Ubah contexts menjadi list[str].
    Format yang didukung:
      - list[str]
      - list[dict] dengan key 'content'
      - dict tunggal
      - nilai lain akan di-cast ke string
    """
    if not contexts:
        return []

    normalized: list[str] = []

    if isinstance(contexts, list):
        for item in contexts:
            if isinstance(item, str):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(str(item.get("content", item.get("text", item.get("page_content", item)))))
            else:
                normalized.append(str(item))
    elif isinstance(contexts, dict):
        normalized.append(str(contexts.get("content", contexts.get("text", contexts.get("page_content", contexts)))))
    else:
        normalized.append(str(contexts))

    return normalized


def extract_eval_records(test_result_path: str, output_path: str | None = None) -> list[dict]:
    """
    Ekstrak hasil testing menjadi format eval:

    [
      {
        "id": "negara-001",
        "dataset": "negara",
        "user_input": "...",
        "response": "...",
        "retrieved_contexts": ["..."]
      }
    ]
    """
    test_result_path = str(test_result_path)

    with open(test_result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Ambil nama file dataset dari metadata, fallback ke nama file input
    source_filename = (
        data.get("upload_and_process", {}).get("filename")
        or Path(test_result_path).name
    )
    dataset = Path(source_filename).stem  # countries.json -> countries

    query_results = data.get("results", [])
    extracted: list[dict] = []

    for idx, item in enumerate(query_results, start=1):
        if item.get("status") not in (None, "ok"):
            continue

        response = item.get("response", {}) or {}

        user_input = response.get("query") or item.get("query", "")
        answer = response.get("answer", "")
        contexts = normalize_contexts(response.get("contexts", []))

        extracted.append({
            "id": f"{dataset}-{idx:03d}",
            "dataset": dataset,
            "user_input": user_input,
            "response": answer,
            "retrieved_contexts": contexts,
        })

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(extracted, f, ensure_ascii=False, indent=2)

    return extracted


if __name__ == "__main__":

    files = [
        "results/20260608_104341_af99a18b.json",
        "results/20260608_105314_0f97e78e.json",
        "results/20260608_110155_516f6709.json",
    ]

    all_rows = []

    for fp in files:
        rows = extract_eval_records(fp)
        all_rows.extend(rows)

    with open(
        "result_hybrid_rag.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    print(f"Total samples: {len(all_rows)}")