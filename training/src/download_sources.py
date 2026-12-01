"""Download candidate source datasets, pinned to exact Hub revisions.

Run:  .venv\\Scripts\\python.exe training\\src\\download_sources.py [--only NAME ...]

Writes raw files to training/data/raw/<name>/ and records provenance
(source URL, revision, license as stated by the dataset card, retrieval
time, SHA-256 of every file) in training/data/raw/manifest.json.

Gated datasets require you to (1) request access on the dataset page and
(2) log in locally with `.venv\\Scripts\\hf auth login`. They are skipped
with a clear message otherwise. This script never stores tokens.

Raw data is git-ignored. Check each license before redistributing anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "training" / "data" / "raw"
MANIFEST = RAW / "manifest.json"

# License values are copied from each dataset card at the pinned revision
# (inspected 2026-11-30); they are the publisher's claim, not legal advice.
SOURCES: dict[str, dict] = {
    "go_emotions": {
        "repo_id": "google-research-datasets/go_emotions",
        "revision": "add492243ff905527e67aeb8b80c082af02207c3",
        "files": [
            "simplified/train-00000-of-00001.parquet",
            "simplified/validation-00000-of-00001.parquet",
            "simplified/test-00000-of-00001.parquet",
            "raw/train-00000-of-00001.parquet",
            "README.md",
        ],
        "license": "apache-2.0 (card); text originates from Reddit comments",
        "gated": False,
    },
    "dair_ai_emotion": {
        "repo_id": "dair-ai/emotion",
        "revision": "cab853a1dbdf4c42c2b3ef2173804746df8825fe",
        "files": [
            "split/train-00000-of-00001.parquet",
            "split/validation-00000-of-00001.parquet",
            "split/test-00000-of-00001.parquet",
            "README.md",
        ],
        "license": "other: 'educational and research purposes only' (card); annotations machine-generated",
        "gated": False,
    },
    "khmer_text_emotional": {
        "repo_id": "phonsobon/Text_Emotional_kh",
        "revision": "53ca7995aa0e77823f552c17817a438652582524",
        "files": [
            "data/train-00000-of-00003.parquet",
            "data/train-00001-of-00003.parquet",
            "data/train-00002-of-00003.parquet",
            "README.md",
        ],
        "license": "apache-2.0 (card); provenance/annotation method not documented",
        "gated": True,
    },
    "khmer_polarity": {
        "repo_id": "rinabuoy/Khmer-Polarity",
        "revision": "a7862d6bc43fb7c55fa28f9ff402e4755a0d4163",
        "files": [
            "data/train-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
            "README.md",
        ],
        "license": "NONE STATED (card has no license) - inspection only, do not redistribute",
        "gated": True,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, spec: dict) -> dict:
    out_dir = RAW / name
    record = {
        "name": name,
        "repo_id": spec["repo_id"],
        "source_url": f"https://huggingface.co/datasets/{spec['repo_id']}",
        "revision": spec["revision"],
        "license_as_stated": spec["license"],
        "gated": spec["gated"],
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [],
        "status": "ok",
    }
    for fname in spec["files"]:
        try:
            p = Path(
                hf_hub_download(
                    repo_id=spec["repo_id"],
                    filename=fname,
                    repo_type="dataset",
                    revision=spec["revision"],
                    local_dir=out_dir,
                )
            )
        except GatedRepoError:
            record["status"] = "skipped: gated - request access on the dataset page, then `hf auth login`"
            print(f"  [{name}] {record['status']}")
            return record
        except HfHubHTTPError as e:
            record["status"] = f"error: {e.__class__.__name__}: {str(e)[:200]}"
            print(f"  [{name}] {record['status']}")
            return record
        record["files"].append(
            {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)}
        )
        print(f"  [{name}] {fname}  {p.stat().st_size / 2**20:.1f} MB")
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(SOURCES), help="download only these sources")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for name in args.only or SOURCES:
        print(f"{name}: {SOURCES[name]['repo_id']}@{SOURCES[name]['revision'][:10]}")
        rec = download(name, SOURCES[name])
        # Never overwrite a previous successful record with a skipped one.
        if rec["status"] == "ok" or manifest.get(name, {}).get("status") != "ok":
            manifest[name] = rec
    RAW.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
