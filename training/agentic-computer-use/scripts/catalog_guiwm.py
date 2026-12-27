"""Catalog gui-wm AgentNet parquet shards using remote parquet metadata.

Reads only the parquet footer (range requests), no image bytes.
Writes logs/guiwm_catalog.json.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
BASE = "https://huggingface.co/datasets/gui-wm/{ds}/resolve/main/{path}"
FS = fsspec.filesystem("https")


def one(ds: str, path: str, size: int) -> dict:
    url = BASE.format(ds=ds, path=path)
    for attempt in range(3):
        try:
            with FS.open(url, "rb") as f:
                pf = pq.ParquetFile(f)
                return {
                    "dataset": ds,
                    "path": path,
                    "size": size,
                    "rows": pf.metadata.num_rows,
                    "row_groups": pf.metadata.num_row_groups,
                    "columns": pf.schema_arrow.names,
                }
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"dataset": ds, "path": path, "size": size, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(1 + attempt * 2)
    return {}


def main() -> None:
    jobs = []
    for tag in ("success", "fail"):
        files = json.loads((LOGS / f"guiwm_{tag}_data_files.json").read_text(encoding="utf-8"))
        ds = "agentnet-success-v1" if tag == "success" else "agentnet-partial-and-fail-v1"
        for f in files:
            jobs.append((ds, f["path"], f.get("size", 0)))
    print("shards:", len(jobs), flush=True)
    out = []
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(one, *j): j for j in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            out.append(rec)
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    out.sort(key=lambda r: (r.get("dataset", ""), r.get("path", "")))
    (LOGS / "guiwm_catalog.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ok = [r for r in out if "error" not in r]
    print("ok:", len(ok), "errors:", len(out) - len(ok))
    for ds in ("agentnet-success-v1", "agentnet-partial-and-fail-v1"):
        rows = sum(r["rows"] for r in ok if r["dataset"] == ds)
        size = sum(r["size"] for r in ok if r["dataset"] == ds)
        print(ds, "files", sum(1 for r in ok if r["dataset"] == ds), "rows", rows, "size_gb", round(size / 1e9, 2))


if __name__ == "__main__":
    main()
