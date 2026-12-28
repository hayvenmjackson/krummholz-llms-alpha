"""Fetch the 30 gui-wm AgentNet parquet shards used by the agentic computer-use dataset.

Reads training/agentic-computer-use/logs/source_manifest.json, downloads each raw
shard from Hugging Face, verifies its SHA-256, and writes it under the repository's
raw shard directory (outside git). The download is reproducible from public sources,
so the training pod does not need the local dataset files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "training" / "agentic-computer-use" / "logs" / "source_manifest.json"
UA = "KrummholzAI-training/0.1 (https://github.com/hayvenmjackson/krummholz-llms-alpha)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(item: dict, out_dir: Path, force: bool) -> tuple[str, str]:
    name = Path(item["local_path"]).name
    dest = out_dir / name
    if dest.exists() and not force and dest.stat().st_size == item["bytes"] and sha256(dest) == item["sha256"]:
        return name, "cached"
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(item["source_url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if tmp.stat().st_size != item["bytes"]:
                raise RuntimeError(f"size {tmp.stat().st_size} != {item['bytes']}")
            digest = sha256(tmp)
            if digest != item["sha256"]:
                raise RuntimeError(f"sha256 {digest} != {item['sha256']}")
            tmp.replace(dest)
            return name, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last = exc
            tmp.unlink(missing_ok=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {name}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "training" / "agentic-computer-use" / "raw" / "gui-wm" / "shards"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(MANIFEST.read_text(encoding="utf-8"))["raw_shards"]
    print(f"fetching {len(items)} shards to {out_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(lambda item: fetch_one(item, out_dir, args.force), items))
    for name, status in results:
        print(f"  {status:10s} {name}", flush=True)
    total = sum(p.stat().st_size for p in out_dir.glob("*.parquet"))
    print(f"OK {len(results)} shards, {total} bytes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
