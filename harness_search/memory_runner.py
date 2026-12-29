"""Memory-only Allagash chat on the released Krummholz harness.

This entry point reuses the released harness judge, BGE embedder, model server and
gateway. The gateway owns the system prompt and injects pinned notes and the five
memory tools; this runner executes memory calls locally. Search is separate:
use ``python -m harness_search.runner`` for the search kit.

    python -m harness_search.memory_runner --harness-dir <bundle> \
        --model-path <gguf> --memory-file <memory.md>
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from . import gateway, memory_chat, runner
from krummholz_memory import MemoryService
from krummholz_memory.proxy import DEFAULT_SYSTEM_PROMPT


class MemoryRunnerError(RuntimeError):
    pass


def _namespace(args) -> SimpleNamespace:
    return SimpleNamespace(
        embedder=args.embedder,
        embedder_threads=args.embedder_threads,
        embedder_timeout=args.embedder_timeout,
        llama_server=args.llama_server,
        model_server=args.model_server,
        model_path=args.model_path,
        ngl=args.ngl,
        ctx_size=args.ctx_size,
        model_load_timeout=args.model_load_timeout,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness_search.memory_runner",
                                     description="Memory-only Allagash chat on the released Krummholz harness")
    parser.add_argument("--harness-dir", default=os.environ.get("KRUMMHOLZ_HARNESS_DIR"))
    parser.add_argument("--gate-binary", default=None)
    parser.add_argument("--bge-model", default=None)
    parser.add_argument("--llama-server", default=None)
    parser.add_argument("--model-path", default=None, help="GGUF for llama-server; omit to attach")
    parser.add_argument("--model-server", choices=["auto", "attach"], default="auto")
    parser.add_argument("--model-alias", default="allagash")
    parser.add_argument("--upstream-url", default=runner.DEFAULT_UPSTREAM)
    parser.add_argument("--embedding-url", default=runner.DEFAULT_EMBEDDING)
    parser.add_argument("--embedder", choices=["auto", "attach"], default="auto")
    parser.add_argument("--embedder-threads", type=int, default=4)
    parser.add_argument("--embedder-timeout", type=float, default=180.0)
    parser.add_argument("--model-load-timeout", type=float, default=180.0)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--port", type=int, default=runner.DEFAULT_GATEWAY_PORT)
    parser.add_argument("--memory-file", default=None)
    parser.add_argument("--system-prompt-file", default=None)
    parser.add_argument("--upstream-timeout", type=float, default=180.0)
    parser.add_argument("--question", default=None)
    parser.add_argument("--show-tools", action="store_true")
    return parser


def run(args) -> int:
    if not args.harness_dir:
        raise MemoryRunnerError("--harness-dir or KRUMMHOLZ_HARNESS_DIR is required for the screened memory chat")
    alias = args.model_alias
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", alias):
        raise MemoryRunnerError(f"Invalid model alias: {alias!r}")
    system_prompt = (Path(args.system_prompt_file).read_text(encoding="utf-8")
                     if args.system_prompt_file else DEFAULT_SYSTEM_PROMPT)
    service = MemoryService(path=args.memory_file)
    memory_dir = Path(args.memory_file).parent if args.memory_file else None
    harness = runner.load_harness(args.harness_dir, gate_binary=args.gate_binary, bge_model=args.bge_model)
    hard_gate = harness.hard_gate
    embedding_origin = runner._origin(hard_gate, args.embedding_url, "--embedding-url")
    upstream_origin = runner._origin(hard_gate, args.upstream_url, "--upstream-url")
    gate = hard_gate.HardGate(binary=harness.gate_binary, assets=harness.root / "upstream",
                              embedding_url=embedding_origin, request_threshold=None,
                              deferred_reply_threshold=None)
    runtime = _namespace(args)
    embedder = None
    model = None
    server = None
    thread = None
    print(f"harness-memory: memory {service.store.path} ({'on' if service.enabled else 'off'}); "
          "memory-only chat, search is separate", file=sys.stderr)
    try:
        embedder, embedder_action = runner.ensure_embedder(runtime, harness, gate, embedding_origin)
        print(f"harness-memory: BGE embedder {embedder_action} at {embedding_origin}", file=sys.stderr)
        model, model_action = runner.ensure_model(runtime, harness, upstream_origin, alias)
        print(f"harness-memory: model server {model_action} at {upstream_origin} (alias {alias})", file=sys.stderr)
        guarded = gateway.GuardedGateway(
            gate, upstream_origin, alias, post=hard_gate.post_json, origin=hard_gate.local_origin,
            upstream_token=os.getenv("INKLING_GATE_UPSTREAM_TOKEN"),
            system_prompt=system_prompt, upstream_timeout=args.upstream_timeout, memory=service)
        server, thread, gateway_port = runner.start_gateway(guarded, args.port)
        print(f"harness-memory: harness gateway at http://127.0.0.1:{gateway_port} "
              f"(model alias {alias}; memory tools on; memory-only chat)", file=sys.stderr)
        return memory_chat.run(f"http://127.0.0.1:{gateway_port}", alias, service,
                               question=args.question, show_tools=args.show_tools)
    finally:
        runner.stop_gateway(server, thread)
        runner.stop_process(model, "model server")
        runner.stop_process(embedder, "BGE embedder")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (MemoryRunnerError, runner.RunnerError) as error:
        print(f"harness-memory: error: {error}", file=sys.stderr)
        return 2
    except memory_chat.MemoryChatError as error:
        print(f"harness-memory: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nharness-memory: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
