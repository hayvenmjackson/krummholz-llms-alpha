"""Regenerate the synthetic test fixtures in this directory.

These rows are authored fixtures for pipeline tests only. They are not training
data and must never be added to the real agentic computer-use dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

BROWSER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": "Open a URL in the active browser tab.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Absolute URL to open."}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click_element",
            "description": "Click an element by its accessibility id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "string", "description": "Accessibility id from the page snapshot."},
                    "reason": {"type": "string", "description": "Short reason for the click."},
                },
                "required": ["element_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into a named input element.",
            "parameters": {
                "type": "object",
                "properties": {"element_id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["element_id", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a keyboard key.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the page or a scrollable region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down"]},
                    "amount": {"type": "integer", "minimum": 1},
                },
                "required": ["direction"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop the task and report the outcome.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]

DESKTOP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "click_element",
            "description": "Click an element by its accessibility id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["element_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into a named input element.",
            "parameters": {
                "type": "object",
                "properties": {"element_id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["element_id", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a keyboard key.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the active view.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down"]},
                    "amount": {"type": "integer", "minimum": 1},
                },
                "required": ["direction"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Focus or open an installed application.",
            "parameters": {
                "type": "object",
                "properties": {"app_name": {"type": "string"}},
                "required": ["app_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop the task and report the outcome.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]

BROWSER_SYSTEM = (
    "You are a computer-use agent operating a web browser through structured accessibility tools. "
    "Inspect the current page state, take one or more tool actions, and stop with finish or a clear final answer."
)
DESKTOP_SYSTEM = (
    "You are a computer-use agent operating a desktop application through structured accessibility tools. "
    "Inspect the current window state, take one or more tool actions, and stop with finish or a clear final answer."
)


def meta(split, category, task_type, app, task_id, trajectory_id, actions, n_steps):
    return {
        "source": "synthetic-test-fixture",
        "license": "CC0-1.0 (test fixture only)",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "split": split,
        "category": category,
        "task_type": task_type,
        "app": app,
        "task_id": task_id,
        "trajectory_id": trajectory_id,
        "actions": actions,
        "n_steps": n_steps,
        "provenance": "synthetic-test-fixture",
        "source_split": "synthetic",
        "converted_at": "2026-12-27",
    }


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def tool(name, content):
    return {"role": "tool", "name": name, "content": content}


def assistant(content="", reasoning=None, calls=None):
    msg = {"role": "assistant"}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    msg["content"] = content
    if calls:
        msg["tool_calls"] = calls
    return msg


ROWS = [
    {
        "id": "sample-browser-001",
        "messages": [
            {"role": "system", "content": BROWSER_SYSTEM},
            {
                "role": "user",
                "content": "Open the Example Notes settings page at https://example.test/notes/settings and switch on the sync option.",
            },
            assistant(
                reasoning="I need to open the notes settings page, then find the sync toggle.",
                calls=[call("navigate", url="https://example.test/notes/settings")],
            ),
            tool("navigate", '{"ok": true, "url": "https://example.test/notes/settings", "title": "Example Notes settings"}'),
            assistant(
                calls=[call("click_element", element_id="sync-toggle", reason="turn on sync")],
            ),
            tool("click_element", '{"ok": true, "element_id": "sync-toggle", "state": "on"}'),
            assistant("Sync is now on for Example Notes. I opened the settings page and switched the sync toggle on."),
        ],
        "tools": BROWSER_TOOLS,
        "meta": meta("train", "browser_text", "settings_change", "Example Browser", "sample-task-b1", "sample-traj-b1", ["navigate", "click_element"], 2),
    },
    {
        "id": "sample-desktop-002",
        "messages": [
            {"role": "system", "content": DESKTOP_SYSTEM},
            {"role": "user", "content": "Open Example Notes and select the Archive folder."},
            assistant(calls=[call("open_app", app_name="Example Notes")]),
            tool("open_app", '{"ok": true, "app": "Example Notes", "window": "main"}'),
            assistant(
                reasoning="The app is open. I will select the Archive folder in the sidebar.",
                calls=[call("click_element", element_id="folder-archive", reason="open the Archive folder")],
            ),
            tool("click_element", '{"ok": true, "element_id": "folder-archive", "selected": true}'),
            assistant(calls=[call("finish", summary="Opened Example Notes and selected the Archive folder.")]),
        ],
        "tools": DESKTOP_TOOLS,
        "meta": meta("train", "desktop_a11y", "open_and_click", "Example Notes", "sample-task-d1", "sample-traj-d1", ["open_app", "click_element", "finish"], 3),
    },
    {
        "id": "sample-browser-003",
        "messages": [
            {"role": "system", "content": BROWSER_SYSTEM},
            {"role": "user", "content": "In the Example Notes search box, type 'meeting notes' and submit the search with Enter."},
            assistant(
                reasoning="I will enter the search text and press Enter to submit it.",
                calls=[
                    call("type_text", element_id="search-box", text="meeting notes"),
                    call("press_key", key="Enter"),
                ],
            ),
            tool("type_text", '{"ok": true, "element_id": "search-box", "typed": true}'),
            tool("press_key", '{"ok": true, "key": "Enter"}'),
            assistant("I typed 'meeting notes' into the search box and pressed Enter to submit the search."),
        ],
        "tools": BROWSER_TOOLS,
        "meta": meta("train", "browser_text", "form_submit", "Example Browser", "sample-task-b2", "sample-traj-b2", ["type_text", "press_key"], 2),
    },
    {
        "id": "sample-desktop-004",
        "messages": [
            {"role": "system", "content": DESKTOP_SYSTEM},
            {"role": "user", "content": "In Example Files, open the Reports folder and scroll down to see the entries below the fold."},
            assistant(calls=[call("click_element", element_id="folder-reports", reason="open the Reports folder")]),
            tool("click_element", '{"ok": true, "element_id": "folder-reports", "opened": true}'),
            assistant(
                reasoning="The Reports folder is open. I will scroll down to reveal the remaining entries.",
                calls=[call("scroll", direction="down", amount=1)],
            ),
            tool("scroll", '{"ok": true, "direction": "down", "scroll_y": 640}'),
            assistant("I opened the Reports folder in Example Files and scrolled down one page to reveal the entries below the fold."),
        ],
        "tools": DESKTOP_TOOLS,
        "meta": meta("train", "desktop_a11y", "inspect_and_scroll", "Example Files", "sample-task-d2", "sample-traj-d2", ["click_element", "scroll"], 2),
    },
    {
        "id": "sample-browser-005",
        "messages": [
            {"role": "system", "content": BROWSER_SYSTEM},
            {"role": "user", "content": "On the Example Notes home page, scroll down and report when the footer is visible."},
            assistant(
                reasoning="I will scroll down to reach the footer.",
                calls=[call("scroll", direction="down", amount=2)],
            ),
            tool("scroll", '{"ok": true, "direction": "down", "footer_visible": true}'),
            assistant(calls=[call("finish", summary="Scrolled to the footer of the Example Notes home page; the footer is visible.")]),
        ],
        "tools": BROWSER_TOOLS,
        "meta": meta("val", "browser_text", "scroll_and_finish", "Example Browser", "sample-task-b3", "sample-traj-b3", ["scroll", "finish"], 2),
    },
    {
        "id": "sample-desktop-006",
        "messages": [
            {"role": "system", "content": DESKTOP_SYSTEM},
            {"role": "user", "content": "In Example Mail, type 'Confirmed for Tuesday' into the reply body and send it with Ctrl+Enter."},
            assistant(
                reasoning="I will type the reply into the draft body and then send it with Ctrl+Enter.",
                calls=[
                    call("type_text", element_id="reply-body", text="Confirmed for Tuesday"),
                    call("press_key", key="Ctrl+Enter"),
                ],
            ),
            tool("type_text", '{"ok": true, "element_id": "reply-body", "typed": true}'),
            tool("press_key", '{"ok": true, "key": "Ctrl+Enter"}'),
            assistant("I typed 'Confirmed for Tuesday' into the reply body and pressed Ctrl+Enter to send it."),
        ],
        "tools": DESKTOP_TOOLS,
        "meta": meta("val", "desktop_a11y", "type_and_submit", "Example Mail", "sample-task-d3", "sample-traj-d3", ["type_text", "press_key"], 2),
    },
]


def main():
    train = [row for row in ROWS if row["meta"]["split"] == "train"]
    val = [row for row in ROWS if row["meta"]["split"] == "val"]
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with (HERE / name).open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"wrote {name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
