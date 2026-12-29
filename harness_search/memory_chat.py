"""Memory-only chat loop for the Allagash harness.

The memory-enabled gateway owns the system prompt and injects pinned notes and the
five memory tools. This client executes memory tool calls locally and sends the
tool results back through the same screened gateway. Search is intentionally not
available in this first memory path; use harness_search.runner for the search kit.
"""
from __future__ import annotations

import json
import sys
from urllib import error as urlerror
from urllib import request as urlrequest


class MemoryChatError(RuntimeError):
    pass


def _post(url: str, body: dict, timeout: float = 180.0) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urlrequest.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urlrequest.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urlerror.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise MemoryChatError(f"Gateway returned HTTP {error.code}: {detail}") from None
    except Exception as error:  # noqa: BLE001
        raise MemoryChatError(f"Gateway request failed: {type(error).__name__}") from None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise MemoryChatError("Gateway returned invalid JSON") from None


def _arguments(call: dict) -> dict:
    raw = (call.get("function") or {}).get("arguments", {})
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def run(gateway_url: str, model: str, service, question: str | None = None, *,
        max_rounds: int = 4, timeout: float = 180.0, show_tools: bool = False) -> int:
    url = gateway_url.rstrip("/") + "/v1/chat/completions"
    messages: list[dict] = []

    def ask(user_text: str) -> str | None:
        messages.append({"role": "user", "content": user_text})
        for _ in range(max(1, max_rounds)):
            payload = {"model": model, "messages": list(messages), "tools": []}
            response = _post(url, payload, timeout=timeout)
            try:
                choice = response["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError):
                raise MemoryChatError("Gateway returned no assistant message") from None
            content = str(message.get("content") or "").strip()
            calls = message.get("tool_calls") or []
            if not calls:
                messages.append({"role": "assistant", "content": content})
                return content
            name_set = set(service.tool_names)
            names = [((call.get("function") or {}).get("name")) for call in calls]
            if any(name not in name_set for name in names):
                raise MemoryChatError("The model asked for a non-memory tool; memory chat is memory-only. "
                                      "Use harness_search.runner for the search kit.")
            messages.append({"role": "assistant", "content": content,
                             "tool_calls": [{"id": call.get("id") or f"memory_{i}", **call}
                                            for i, call in enumerate(calls)]})
            for index, call in enumerate(calls):
                function = call.get("function") or {}
                name = function.get("name")
                if show_tools:
                    print(f"[memory:{name}] {json.dumps(_arguments(call), ensure_ascii=False)}", file=sys.stderr)
                result = service.execute(name, _arguments(call), messages)
                if show_tools:
                    print(f"[memory:{name} ->] {json.dumps(result, ensure_ascii=False)[:300]}", file=sys.stderr)
                messages.append({"role": "tool", "tool_call_id": call.get("id") or f"memory_{index}",
                                 "name": name, "content": json.dumps(result, ensure_ascii=False)})
        raise MemoryChatError("Memory tool loop exceeded its round limit")

    if question is not None:
        answer = ask(question)
        print(answer or "")
        return 0
    print("Allagash memory chat (memory-only; search is separate). /exit to quit.", file=sys.stderr)
    while True:
        try:
            user_text = input("> ")
        except EOFError:
            break
        if not user_text.strip():
            continue
        if user_text.strip().lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        try:
            answer = ask(user_text)
        except MemoryChatError as error:
            print(f"harness-memory: error: {error}", file=sys.stderr)
            continue
        print(answer or "(no public reply)")
    return 0
