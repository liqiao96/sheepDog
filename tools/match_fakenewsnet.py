#!/usr/bin/env python3
"""Match SheepDog article texts to public FakeNewsNet metadata conservatively."""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pickle


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    return " ".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def load_metadata(root):
    csv.field_size_limit(10_000_000)
    rows = []
    for label, filename in [(1, "politifact_fake.csv"), (0, "politifact_real.csv")]:
        with (root / "dataset" / filename).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["label"] = label
                rows.append(row)
    return rows


def match_article(text, label, rows, by_label_norm):
    norm = normalize(text)
    if not norm:
        return None, "empty"
    # Exact normalized body match only; title matches are not enough to establish identity.
    candidates = by_label_norm[label].get(norm, [])
    if len(candidates) == 1:
        return candidates[0], "exact_normalized_body"
    if len(candidates) > 1:
        return None, "ambiguous_exact_body"

    # Detect a potential cross-label/source collision separately; never resolve it by guessing.
    cross = [r for r in rows if normalize(r.get("title", "")) == norm]
    if cross:
        return None, "title_collision_requires_review"
    return None, "unmatched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="SheepDog data directory")
    ap.add_argument("--fakenewsnet-root", type=Path, required=True, help="FakeNewsNet checkout")
    ap.add_argument("--output-dir", type=Path, default=Path("data/source_metadata"))
    args = ap.parse_args()

    rows = load_metadata(args.fakenewsnet_root)
    by_label_norm = defaultdict(lambda: defaultdict(list))
    for row in rows:
        # IDs and source URLs are unique metadata; title is retained for audit only.
        key = normalize(row.get("title", ""))
        if key:
            by_label_norm[row["label"]][key].append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "test"):
        with (args.data_root / "news_articles" / f"politifact_{split}.pkl").open("rb") as f:
            dataset = pickle.load(f)
        result = []
        counts = defaultdict(int)
        for idx, (text, label) in enumerate(zip(dataset["news"], dataset["labels"])):
            # The published FakeNewsNet metadata stores article URLs and titles, but not full
            # bodies. The body-to-CSV join cannot be asserted without title/URL alignment.
            found, method = None, "source_body_not_in_metadata"
            text_norm = normalize(text)
            # Search a title only when the entire normalized metadata title occurs as a span
            # near the start of the full article text; keep ties unresolved.
            candidates = []
            for row in rows:
                if row["label"] != int(label):
                    continue
                title = normalize(row.get("title", ""))
                if len(title) >= 12 and title in text_norm[: max(2000, len(title) * 8)]:
                    candidates.append(row)
            if len(candidates) == 1:
                found, method = candidates[0], "unique_title_substring_candidate"
            elif len(candidates) > 1:
                method = "ambiguous_title_substring_candidates"

            counts[method] += 1
            item = {
                "split": split,
                "sheepdog_index": idx,
                "label": int(label),
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "match_status": "candidate_unverified" if found else "unmatched",
                "match_method": method,
                "fakenewsnet_id": found.get("id") if found else None,
                "news_url": found.get("news_url") if found else None,
                "title": found.get("title") if found else None,
                "source_label": found["label"] if found else None,
            }
            result.append(item)
        out = args.output_dir / f"politifact_{split}_source_matches.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for item in result:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary[split] = {"n": len(result), "counts": dict(counts), "output": str(out)}

    manifest = {
        "source": "KaiDMML/FakeNewsNet current public dataset CSVs",
        "source_url": "https://github.com/KaiDMML/FakeNewsNet/tree/master/dataset",
        "matching_policy": "title substring produces review candidates only; no automatic verified joins",
        "results": summary,
    }
    (args.output_dir / "README.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
