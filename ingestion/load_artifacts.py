"""Install a Colab-built index bundle into the app, then validate it.

    python -m ingestion.load_artifacts path/to/rag_index_artifacts.zip
    python -m ingestion.load_artifacts path/to/artifacts_dir/

Copies chunks.jsonl / faiss.index / bm25.pkl / manifest.json into the directory
the app reads from (data/index/ by default, or wherever INDEX_DIR points) and runs
`store.validate_index()` so you can verify Checkpoint 1 against the REAL manifest.

This is the "heavy compute on Colab, inference on free tiers" seam: the notebook
`ingestion/build_index_colab.ipynb` produces the bundle on a T4; this consumes it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from ingestion import store

REQUIRED = ["chunks.jsonl", "faiss.index", "bm25.pkl", "manifest.json"]


def _find_bundle_root(root: Path) -> Path:
    """Return the dir that actually contains the 4 required files (handles a
    single wrapping folder inside the zip)."""
    if all((root / f).exists() for f in REQUIRED):
        return root
    for sub in root.iterdir():
        if sub.is_dir() and all((sub / f).exists() for f in REQUIRED):
            return sub
    raise SystemExit(f"Bundle missing required files {REQUIRED} under {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="zip file or directory of the Colab artifacts")
    args = ap.parse_args()

    src = Path(args.source)
    if not src.exists():
        raise SystemExit(f"{src} not found")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if src.is_file() and src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
            bundle = _find_bundle_root(tmp)
        else:
            bundle = _find_bundle_root(src)

        store.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        for f in REQUIRED:
            shutil.copy2(bundle / f, store.INDEX_DIR / f)
        print(f"Installed artifacts -> {store.INDEX_DIR}")

    report = store.validate_index()
    print(json.dumps(report, indent=2))
    if not report.get("ok"):
        print("VALIDATION FAILED — counts do not agree.", file=sys.stderr)
        sys.exit(1)
    print(f"\nOK: {report['manifest_n_chunks']:,} chunks, "
          f"model={report['embedding_model']}, built {report['created_utc']}")


if __name__ == "__main__":
    main()
