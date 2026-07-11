"""Install a Colab-built index bundle into the app, then validate it.

    python -m ingestion.load_artifacts path/to/rag_index_artifacts.zip
    python -m ingestion.load_artifacts path/to/artifacts_dir/
    python -m ingestion.load_artifacts <bundle> --validate   # also load via the app retriever
    python -m ingestion.load_artifacts --validate            # validate the already-installed index

Copies chunks.jsonl / faiss.index / bm25.pkl / manifest.json into the directory
the app reads from (data/index/ by default, or wherever INDEX_DIR points) and runs
`store.validate_index()` so you can verify Checkpoint 1 against the REAL manifest.

With --validate it additionally loads the index through the app's HybridRetriever
(the exact code path the API uses) and prints the loaded chunk count — proving the
bundle is not just file-consistent but actually queryable the moment you return
with the zip.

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
# Optional artifacts a Colab bundle may also carry.
OPTIONAL_INDEX = ["faiss_fp16.index"]          # -> data/index/
OPTIONAL_RESULTS_GLOB = "latency_colab_*.json"  # -> eval/results/


def _find_bundle_root(root: Path) -> Path:
    """Return the dir that actually contains the 4 required files (handles a
    single wrapping folder inside the zip)."""
    if all((root / f).exists() for f in REQUIRED):
        return root
    for sub in root.iterdir():
        if sub.is_dir() and all((sub / f).exists() for f in REQUIRED):
            return sub
    raise SystemExit(f"Bundle missing required files {REQUIRED} under {root}")


def install(src: Path) -> None:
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
        for f in OPTIONAL_INDEX:
            if (bundle / f).exists():
                shutil.copy2(bundle / f, store.INDEX_DIR / f)
                print(f"  + optional {f}")
        # Colab latency results -> eval/results/ so make_results_md can consume them
        results_dir = Path(__file__).resolve().parent.parent / "eval" / "results"
        for lat in bundle.glob(OPTIONAL_RESULTS_GLOB):
            results_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lat, results_dir / lat.name)
            print(f"  + {lat.name} -> eval/results/")
    print(f"Installed artifacts -> {store.INDEX_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", nargs="?", default=None,
                    help="zip file or directory of the Colab artifacts (omit to just validate)")
    ap.add_argument("--validate", action="store_true",
                    help="also load the index through the app retriever and print n_chunks")
    args = ap.parse_args()

    if args.source:
        install(Path(args.source))
    elif not store.indexes_exist():
        raise SystemExit(
            "No source given and no index present. Provide a bundle path, e.g.\n"
            "  python -m ingestion.load_artifacts rag_index_artifacts.zip --validate"
        )

    # File-consistency check (always).
    report = store.validate_index()
    print(json.dumps(report, indent=2))
    if not report.get("ok"):
        print("VALIDATION FAILED - counts do not agree.", file=sys.stderr)
        sys.exit(1)

    # --validate: prove the app can actually load & query the index.
    if args.validate:
        from retrieval.retriever import HybridRetriever

        r = HybridRetriever().load()
        print(f"\n[--validate] app retriever loaded index OK: n_chunks = {r.n_chunks:,}")
        assert r.n_chunks == report["manifest_n_chunks"], "retriever count != manifest!"

    m = report
    print(f"\nCheckpoint 1 OK: {m['manifest_n_chunks']:,} chunks | "
          f"model={m['embedding_model']} | dim={m['embedding_dim']} | built {m['created_utc']}")


if __name__ == "__main__":
    main()
