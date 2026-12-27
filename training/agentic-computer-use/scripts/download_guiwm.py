"""Download a curated subset of gui-wm AgentNet parquet shards.

Resumable, parallel, direct HTTPS downloads from Hugging Face. Only the
selected shards are pulled (see SELECTED below); the full pools are 13.1 GB
and 29.4 GB, so the subset is intentional and documented in MANIFEST.json.

Usage: python scripts/download_guiwm.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "gui-wm" / "shards"
LOGS = ROOT / "logs"
RAW.mkdir(parents=True, exist_ok=True)
BASE = "https://huggingface.co/datasets/gui-wm/{ds}/resolve/main/{path}"
HEADERS = {"User-Agent": "krummholz-data-audit/1.0"}

# Balanced across success and partial/fail pools, all eight app families.
# Chosen for rows per MB so ~3,600 transitions arrive in ~600 MB.
SELECTED = [
    # Already completed in the first pass:
    ("agentnet-success-v1", "data/chrome-part-00024.parquet"),
    ("agentnet-success-v1", "data/chrome-part-00025.parquet"),
    ("agentnet-success-v1", "data/gimp-part-00008.parquet"),
    ("agentnet-success-v1", "data/gimp-part-00020.parquet"),
    ("agentnet-success-v1", "data/libreoffice_calc-part-00002.parquet"),
    # Remaining, smallest first so row counts land early:
    ("agentnet-partial-and-fail-v1", "data/libreoffice_calc-part-00001.parquet"),
    ("agentnet-partial-and-fail-v1", "data/libreoffice_impress-part-00036.parquet"),
    ("agentnet-partial-and-fail-v1", "data/libreoffice_writer-part-00021.parquet"),
    ("agentnet-partial-and-fail-v1", "data/libreoffice_impress-part-00041.parquet"),
    ("agentnet-partial-and-fail-v1", "data/gimp-part-00002.parquet"),
    ("agentnet-success-v1", "data/libreoffice_writer-part-00003.parquet"),
    ("agentnet-success-v1", "data/vs_code-part-00036.parquet"),
    ("agentnet-success-v1", "data/vs_code-part-00040.parquet"),
    ("agentnet-partial-and-fail-v1", "data/vlc-part-00006.parquet"),
    ("agentnet-partial-and-fail-v1", "data/vs_code-part-00067.parquet"),
    ("agentnet-partial-and-fail-v1", "data/chrome-part-00034.parquet"),
    ("agentnet-success-v1", "data/libreoffice_impress-part-00017.parquet"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(ds: str, path: str) -> dict:
    name = f"{ds}__{path.replace('/', '__')}"
    out = RAW / name
    url = BASE.format(ds=ds, path=path)
    expected = None
    # Resume a .part file if present.
    part = out.with_suffix(out.suffix + ".part")
    if out.exists() and out.stat().st_size > 0:
        return {"dataset": ds, "source_path": path, "url": url, "local": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "status": "cached"}
    have = part.stat().st_size if part.exists() else 0
    for attempt in range(8):
        try:
            headers = dict(HEADERS)
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                if r.status_code == 200 and have:
                    # Server ignored Range; restart.
                    have = 0
                    part.unlink(missing_ok=True)
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1024 * 128):
                        if chunk:
                            f.write(chunk)
                            have += len(chunk)
            part.replace(out)
            return {"dataset": ds, "source_path": path, "url": url, "local": str(out), "bytes": out.stat().st_size, "sha256": sha256(out), "status": "downloaded"}
        except Exception as exc:  # noqa: BLE001
            wait = min(30, 3 + attempt * 3)
            print(f"retry {attempt+1} {name}: {type(exc).__name__}: {str(exc)[:100]} (have {have}); wait {wait}s", flush=True)
            time.sleep(wait)
            if part.exists():
                have = part.stat().st_size
    return {"dataset": ds, "source_path": path, "url": url, "local": str(out), "status": "failed", "have": have}


def main() -> None:
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(download, ds, p): (ds, p) for ds, p in SELECTED}
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            mb = rec.get("bytes", rec.get("have", 0)) / 1e6
            print(f"{rec['status']:10s} {rec['dataset']} {rec['source_path']} {mb:.1f} MB elapsed={time.time()-t0:.0f}s", flush=True)
    results.sort(key=lambda r: (r["dataset"], r["source_path"]))
    (LOGS / "guiwm_download_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    ok = [r for r in results if r["status"] in ("cached", "downloaded")]
    print(f"done: {len(ok)}/{len(results)} ok, {sum(r['bytes'] for r in ok)/1e6:.1f} MB, elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
