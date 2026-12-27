"""Summarize each gui-wm parquet shard (small columns only, remote range reads).

Writes logs/guiwm_shard_summary.json with trajectory ids, split, task id,
main/branch counts, action types and judged outcomes for shard selection.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
BASE = "https://huggingface.co/datasets/gui-wm/{ds}/resolve/main/{path}"
FS = fsspec.filesystem("https")
COLS = [
    "task_id",
    "domain",
    "trajectory",
    "split",
    "transition_role",
    "origin",
    "candidate_origin",
    "judged_outcome",
    "judged_behaviour",
    "action_pyautogui",
    "action_nl",
]


def one(ds: str, path: str, size: int) -> dict:
    url = BASE.format(ds=ds, path=path)
    for attempt in range(3):
        try:
            with FS.open(url, "rb") as f:
                pf = pq.ParquetFile(f)
                cols = [c for c in COLS if c in pf.schema_arrow.names]
                tbl = pf.read(columns=cols)
                rows = tbl.to_pylist()
            C = lambda k: Counter(str(r.get(k)) for r in rows)  # noqa: E731
            actions = Counter((r.get("action_pyautogui") or "").split("(")[0] for r in rows)
            return {
                "dataset": ds,
                "path": path,
                "size": size,
                "rows": len(rows),
                "trajectories": sorted({r["trajectory"] for r in rows if r.get("trajectory")}),
                "task_ids": sorted({r["task_id"] for r in rows if r.get("task_id")}),
                "domains": dict(C("domain")),
                "splits": dict(C("split")),
                "roles": dict(C("transition_role")),
                "origins": dict(C("origin")),
                "candidate_origins": dict(C("candidate_origin")),
                "outcomes": dict(C("judged_outcome")),
                "behaviour": dict(C("judged_behaviour")),
                "actions": dict(actions),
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
    out, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(one, *j): j for j in jobs}
        for fut in as_completed(futs):
            out.append(fut.result())
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} elapsed={time.time()-t0:.0f}s", flush=True)
    out.sort(key=lambda r: (r.get("dataset", ""), r.get("path", "")))
    (LOGS / "guiwm_shard_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ok = [r for r in out if "error" not in r]
    print("ok:", len(ok), "errors:", len(out) - len(ok), "elapsed", round(time.time() - t0, 1))
    for ds in ("agentnet-success-v1", "agentnet-partial-and-fail-v1"):
        sub = [r for r in ok if r["dataset"] == ds]
        print(ds, "shards", len(sub), "rows", sum(r["rows"] for r in sub), "trajs", len({t for r in sub for t in r["trajectories"]}))
        print("  splits", dict(sum((Counter(r["splits"]) for r in sub), Counter())))
        print("  roles", dict(sum((Counter(r["roles"]) for r in sub), Counter())))


if __name__ == "__main__":
    main()
