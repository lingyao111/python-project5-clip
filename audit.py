"""Check the original CSV and the ten demo links without copying news content."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def audit(path):
    manifest = json.loads((ROOT / "assets.json").read_text(encoding="utf8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["data.csv"]:
        raise ValueError("原始 data.csv 与课程清单不一致")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {row["article_id"]: row for row in rows}
    matches = sum(by_id[Path(key).stem]["image_sha256"] == value
                  for key, value in manifest.items() if key.startswith("demo_data/images/"))
    return {"rows": len(rows), "unique_article_ids": len(by_id), "csv_sha256": digest,
            "unique_image_hash_fields": len(set(x["image_sha256"] for x in rows)),
            "topics": dict(Counter(x["topic"] for x in rows)),
            "demo_metadata_hash_matches": matches}


if __name__ == "__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data.csv"), indent=2))
