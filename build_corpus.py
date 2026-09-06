"""Build the training corpus from PUBHEALTH.

Source
------
PUBHEALTH (Kotonya & Toni, 2020) is a fact-checking dataset of public-health
claims, each reviewed by a fact-checking organisation and labelled
true / false / mixture / unproven. Mirror: the OpenMed/PubHealth-Processed
copy on the Hugging Face datasets server.

Why this source, and why only this source
-----------------------------------------
Both labels are drawn from the *same* distribution: claims that somebody
thought worth fact-checking. That matters more than raw volume.

The obvious alternative -- PubMed abstracts as the genuine class, a
misinformation set as the fake class -- would reintroduce exactly the defect
this project already fixed once. The model would learn to separate
"abstract-shaped text" from "web-claim-shaped text", score perfectly on its
own test set, and be useless on real input. Any future source added here must
supply *both* labels, or be paired with one that balances it.

PUBHEALTH also carries political fact-checks from PolitiFact/PunditFact, so
rows are filtered to those that are actually about health.

Usage
-----
    python3 build_corpus.py            # writes corpus.jsonl
    python3 build_corpus.py --limit 500
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from preprocess import TextPreprocessor

DATASET = "OpenMed/PubHealth-Processed"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
SPLITS = ("train", "validation", "test")
PAGE_SIZE = 100

RAW_CACHE = Path("data/pubhealth_raw.jsonl")
CORPUS_PATH = Path("corpus.jsonl")

# Only decisive labels become training data. "mixture" and "unproven" are
# genuinely ambiguous; forcing them into a binary target teaches the model to
# be confident about things the fact-checkers were not.
LABEL_MAP = {"true": 1, "false": 0}

# Fact-checking desks that cover politics rather than health.
POLITICAL_MARKERS = re.compile(
    r"\b(punditfact|politifact|foreign policy|elections?|campaign|congress|"
    r"immigration|taxes|federal budget|guns?|crime|terrorism)\b",
    re.IGNORECASE,
)

HEALTH_SUBJECT_MARKERS = re.compile(
    r"\b(health|medical|medicine|cancer|screening|disease|drug|vaccin\w*|"
    r"nutrition|diet|surgery|treatment|therapy|clinical|patient|hospital|"
    r"webmd|healthnewsreview|public health|covid|coronavirus|virus|obesity|"
    r"pregnan\w*|mental health|children'?s health|women'?s health)\b",
    re.IGNORECASE,
)

MIN_WORDS = 5
MAX_WORDS = 120


def fetch_split(split, session_delay=0.6):
    """Page one split out of the datasets server."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": PAGE_SIZE,
            }
        )
        request = urllib.request.Request(
            f"{ROWS_URL}?{query}", headers={"User-Agent": "BioVeritas-corpus-builder"}
        )

        # The datasets server rate-limits bulk paging, so back off and retry
        # rather than losing a half-finished download.
        payload = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 502, 503, 504) and attempt < 5:
                    wait = 5 * (2 ** attempt)
                    print(
                        f"  {split}: HTTP {exc.code} at offset {offset}, "
                        f"retrying in {wait}s",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                    continue
                raise SystemExit(f"Download failed for split {split}: {exc}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < 5:
                    time.sleep(5 * (2 ** attempt))
                    continue
                raise SystemExit(f"Download failed for split {split}: {exc}") from exc

        if payload is None:
            raise SystemExit(f"Download failed for split {split}: no response")

        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break

        rows.extend(batch)
        total = payload.get("num_rows_total")
        offset += len(batch)
        print(f"  {split}: {offset}/{total}", end="\r", file=sys.stderr)
        if total and offset >= total:
            break
        time.sleep(session_delay)

    print(f"  {split}: {len(rows)} rows          ", file=sys.stderr)
    return rows


def download(force=False):
    if RAW_CACHE.exists() and not force:
        print(f"Using cached {RAW_CACHE}", file=sys.stderr)
        with RAW_CACHE.open() as handle:
            return [json.loads(line) for line in handle]

    print(f"Downloading {DATASET}...", file=sys.stderr)
    rows = []
    for split in SPLITS:
        for row in fetch_split(split):
            row["_split"] = split
            rows.append(row)

    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with RAW_CACHE.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Cached {len(rows)} rows to {RAW_CACHE}", file=sys.stderr)
    return rows


def is_health_related(claim, subjects, preprocessor):
    """Keep rows that are about health, drop the political fact-checks."""
    subjects = subjects or ""
    if POLITICAL_MARKERS.search(subjects):
        return False
    if HEALTH_SUBJECT_MARKERS.search(subjects):
        return True
    # Fall back to the project's own medical vocabulary on the claim itself.
    return bool(preprocessor.extract_keywords(claim))


def clean_claim(text):
    text = (text or "").strip()
    # Several claims arrive wrapped in stray quoting from the source export.
    text = re.sub(r'^["“]+|["”]+$', "", text).strip()
    return re.sub(r"\s+", " ", text)


def build(limit=None, force=False):
    preprocessor = TextPreprocessor()
    rows = download(force=force)

    seen = set()
    records, skipped = [], {"label": 0, "length": 0, "topic": 0, "duplicate": 0}

    for row in rows:
        label = LABEL_MAP.get(str(row.get("label", "")).strip().lower())
        if label is None:
            skipped["label"] += 1
            continue

        claim = clean_claim(row.get("claim"))
        word_count = len(claim.split())
        if not (MIN_WORDS <= word_count <= MAX_WORDS):
            skipped["length"] += 1
            continue

        if not is_health_related(claim, row.get("subjects"), preprocessor):
            skipped["topic"] += 1
            continue

        key = claim.lower()
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)

        records.append(
            {
                "text": claim,
                "label": label,
                # Provenance, so any sample can be traced back to its review.
                "source": "PUBHEALTH",
                "source_id": row.get("claim_id"),
                "source_label": row.get("label"),
                "subjects": (row.get("subjects") or "").strip(),
                "origin_split": row.get("_split"),
            }
        )
        if limit and len(records) >= limit:
            break

    return records, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-download the source")
    parser.add_argument("--out", default=str(CORPUS_PATH))
    args = parser.parse_args()

    records, skipped = build(limit=args.limit, force=args.force)

    genuine = sum(1 for r in records if r["label"] == 1)
    fake = len(records) - genuine

    out = Path(args.out)
    with out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    print(f"\nWrote {len(records)} samples to {out}")
    print(f"  genuine (true) : {genuine}")
    print(f"  fake (false)   : {fake}")
    print(f"  skipped        : {skipped}")


if __name__ == "__main__":
    main()
