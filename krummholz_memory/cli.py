"""Command-line interface for the on-device memory store and proxy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

from .proxy import DEFAULT_SYSTEM_PROMPT, ProxyConfig, serve
from .service import MemoryService
from .store import MemoryError, MemoryStore, default_path


def _store(args) -> MemoryStore:
    return MemoryStore(path=args.memory_file)


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _token(args, store: MemoryStore) -> str:
    if args.token:
        return args.token
    if args.token_file:
        path = Path(args.token_file).expanduser()
    else:
        path = store.path.parent / "krummholz-memory.token"
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        raise MemoryError(f"Cannot read token file {path}; run init or pass --token") from None


def cmd_init(args) -> int:
    store = _store(args)
    status = store.ensure()
    token_path = Path(args.token_file).expanduser() if args.token_file else store.path.parent / "krummholz-memory.token"
    created = not token_path.exists()
    if created:
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass
    _print({"status": "initialised", "memory": status, "token_file": str(token_path),
            "token_created": created})
    return 0


def cmd_status(args) -> int:
    _print(_store(args).status())
    return 0


def cmd_list(args) -> int:
    store = _store(args)
    items = store.active_items()
    _print({"status": "ok", "enabled": store.enabled, "count": len(items),
            "items": [item.as_dict() for item in items]})
    return 0


def cmd_search(args) -> int:
    store = _store(args)
    items = store.search(args.query, max_results=args.max_results)
    _print({"status": "ok", "query": args.query, "count": len(items),
            "results": [item.as_dict() for item in items]})
    return 0


def cmd_add(args) -> int:
    store = _store(args)
    status, item = store.add(args.text, args.category, until=args.until)
    _print({"status": status, "item": item.as_dict() if item else None})
    return 0 if status in {"saved", "duplicate"} else 1


def cmd_forget(args) -> int:
    store = _store(args)
    _print(store.forget(id=args.id, match=args.match))
    return 0


def cmd_mode(args) -> int:
    store = _store(args)
    _print(store.set_mode(args.mode))
    return 0


def cmd_prune(args) -> int:
    store = _store(args)
    _print(store.prune(apply=args.apply))
    return 0


def cmd_wipe(args) -> int:
    store = _store(args)
    _print(store.wipe(confirm=args.confirm))
    return 0


def cmd_edit(args) -> int:
    store = _store(args)
    store.ensure()
    editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano")
    import subprocess
    return subprocess.call([editor, str(store.path)])


def cmd_serve(args) -> int:
    store = _store(args)
    token = _token(args, store)
    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8") if args.system_prompt_file else DEFAULT_SYSTEM_PROMPT
    service = MemoryService(store)
    config = ProxyConfig(upstream=args.upstream, model=args.model, token=token, service=service,
                         system_prompt=system_prompt, host=args.host, port=args.port,
                         timeout=args.timeout, max_rounds=args.max_rounds)
    serve(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m krummholz_memory",
                                     description="Krummholz on-device memory store and local proxy")
    parser.add_argument("--memory-file", default=None, help="memory.md path (default: OS app-data path)")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create memory.md and a local proxy token")
    init.add_argument("--token-file", default=None)
    init.set_defaults(func=cmd_init)

    status = sub.add_parser("status", help="show memory status")
    status.set_defaults(func=cmd_status)

    listing = sub.add_parser("list", help="list saved notes")
    listing.set_defaults(func=cmd_list)

    search = sub.add_parser("search", help="search saved notes")
    search.add_argument("query")
    search.add_argument("--max-results", type=int, default=5)
    search.set_defaults(func=cmd_search)

    add = sub.add_parser("add", help="add a note as the user")
    add.add_argument("text")
    add.add_argument("--category", default="other", choices=["about_me", "work_and_projects", "preferences", "other"])
    add.add_argument("--until", default=None)
    add.set_defaults(func=cmd_add)

    forget = sub.add_parser("forget", help="forget a note")
    forget.add_argument("--id", default=None)
    forget.add_argument("--match", default=None)
    forget.set_defaults(func=cmd_forget)

    on = sub.add_parser("on", help="turn memory on in memory.md")
    on.set_defaults(func=cmd_mode, mode="on")
    off = sub.add_parser("off", help="turn memory off in memory.md")
    off.set_defaults(func=cmd_mode, mode="off")

    prune = sub.add_parser("prune", help="preview or remove expired notes")
    prune.add_argument("--apply", action="store_true")
    prune.set_defaults(func=cmd_prune)

    wipe = sub.add_parser("wipe", help="delete memory.md and state (requires --confirm)")
    wipe.add_argument("--confirm", action="store_true")
    wipe.set_defaults(func=cmd_wipe)

    edit = sub.add_parser("edit", help="open memory.md in your editor")
    edit.set_defaults(func=cmd_edit)

    serve_p = sub.add_parser("serve", help="run the local OpenAI-compatible memory proxy")
    serve_p.add_argument("--upstream", required=True, help="loopback model server, e.g. http://127.0.0.1:8080")
    serve_p.add_argument("--model", required=True, help="model alias exposed by the proxy")
    serve_p.add_argument("--token", default=None)
    serve_p.add_argument("--token-file", default=None)
    serve_p.add_argument("--system-prompt-file", default=None)
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)
    serve_p.add_argument("--timeout", type=float, default=180.0)
    serve_p.add_argument("--max-rounds", type=int, default=4)
    serve_p.set_defaults(func=cmd_serve)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except MemoryError as error:
        print(f"krummholz-memory: error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
