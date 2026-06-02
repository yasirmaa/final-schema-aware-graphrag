"""
Simple pipeline: normalize JSON and extract schemas using app.normalizer

Usage:
  python app/pipeline.py --input sample/negara.json --output-dir outputs

The script saves:
  - original.json         (original input)
  - normalized.json       (full normalized root)
  - schemas.json          (extracted JSON Schemas per list)
  - meta.json             (_meta from normalized)
  - <list>.json           (each normalized list saved separately)
"""

import json
from pathlib import Path
from typing import Any, Optional
import argparse

from app.normalizer import process


def _save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_pipeline(raw_data: Any, output_dir: Optional[Path] = None) -> Path:
    if output_dir is None:
        output_dir = Path("outputs")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process (normalize + extract schemas). process() will optionally save normalized.json
    normalized_root, schemas = process(raw_data, save_dir=output_dir)

    # Ensure all artifacts are saved
    _save_json(raw_data, output_dir / "original.json")
    _save_json(normalized_root, output_dir / "normalized.json")
    _save_json(schemas, output_dir / "schemas.json")
    _save_json(normalized_root.get("_meta", {}), output_dir / "meta.json")

    # Save each list separately
    for key, records in normalized_root.items():
        if key == "_meta":
            continue
        _save_json(records, output_dir / f"{key}.json")

    print(f"Saved pipeline outputs to: {output_dir}")
    return output_dir


def run_from_file(input_path: str, output_dir: Optional[str] = None) -> Path:
    p = Path(input_path)
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out_dir = Path(output_dir) if output_dir else None
    return run_pipeline(raw, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize JSON and extract schemas (simple pipeline)."
    )
    parser.add_argument("--input", "-i", required=True, help="Path to input JSON file")
    parser.add_argument(
        "--output-dir", "-o", required=False, help="Directory to save outputs (default: outputs)"
    )
    args = parser.parse_args()

    out = run_from_file(args.input, args.output_dir)
    print(f"Done. Outputs available in: {out}")


if __name__ == "__main__":
    main()
