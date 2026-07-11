"""Resumable, disk-checkpointed iteration for long eval runs.

Each completed item's result is appended (and flushed) to a JSONL progress file
keyed by item id. If a run is interrupted (rate-limit stall, Ctrl-C, crash), the
completed items are already on disk; re-running skips them and continues. This
means a 200-question Cohere eval never loses finished work.

Self-test (proves resume works, no key needed):
    python -m eval.checkpoint --selftest
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List


class ResumableRunner:
    def __init__(self, progress_path: str | Path):
        self.progress_path = Path(progress_path)
        self._done: Dict[str, Dict] = {}
        if self.progress_path.exists():
            for line in self.progress_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._done[str(rec["__id__"])] = rec

    @property
    def completed_ids(self) -> set:
        return set(self._done)

    def run(
        self,
        items: Iterable[Any],
        id_of: Callable[[Any], Any],
        work: Callable[[Any], Dict],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> List[Dict]:
        """Process `items`, persisting each result as it completes.

        `work(item)` must return a JSON-serializable dict. Exceptions propagate
        AFTER previously completed items are safely on disk (so a rerun resumes).
        """
        items = list(items)
        results: List[Dict] = []
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        f = self.progress_path.open("a", encoding="utf-8")
        try:
            for item in items:
                iid = str(id_of(item))
                if iid in self._done:
                    results.append(self._done[iid])
                    continue
                rec = {"__id__": iid, **work(item)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                self._done[iid] = rec
                results.append(rec)
                if on_progress:
                    on_progress(len(results), len(items))
        finally:
            f.close()
        return results

    def clear(self) -> None:
        if self.progress_path.exists():
            self.progress_path.unlink()


def _selftest() -> None:
    import tempfile

    pp = Path(tempfile.mkdtemp()) / "demo.progress.jsonl"
    items = list(range(10))
    calls = {"n": 0}

    def work_fail(x):
        if x == 5:
            raise RuntimeError("simulated interruption (rate-limit stall)")
        calls["n"] += 1
        return {"val": x * x}

    print("PASS 1 (will be interrupted at item 5)...")
    r1 = ResumableRunner(pp)
    try:
        r1.run(items, id_of=lambda x: x, work=work_fail)
        raise SystemExit("FAIL: expected an interruption but none occurred")
    except RuntimeError as e:
        persisted = [l for l in pp.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"  interrupted as expected: {e}")
        print(f"  persisted {len(persisted)} completed items to disk (ids 0-4)")
        assert len(persisted) == 5

    def work_ok(x):
        calls["n"] += 1
        return {"val": x * x}

    print("PASS 2 (resume)...")
    r2 = ResumableRunner(pp)
    print(f"  resume sees already-done ids: {sorted(int(i) for i in r2.completed_ids)}")
    res = r2.run(items, id_of=lambda x: x, work=work_ok)
    new_in_pass2 = calls["n"] - 5
    print(f"  completed all {len(res)} items; NEW work() calls in pass 2 = {new_in_pass2} "
          f"(expected 5 = items 5-9)")
    assert len(res) == 10
    assert [x["val"] for x in res] == [i * i for i in range(10)]
    assert new_in_pass2 == 5, "a completed item was wrongly recomputed"
    r2.clear()
    print("RESUME OK: no completed item recomputed; final results correct; progress file cleared.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    else:
        ap.print_help()
