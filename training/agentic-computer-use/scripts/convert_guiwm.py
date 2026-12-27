"""Convert gui-wm AgentNet Ubuntu accessibility-tree transitions into MiniCPM5-1B SFT rows.

Source: gui-wm/agentnet-success-v1 and gui-wm/agentnet-partial-and-fail-v1
(Apache 2.0; Qwen3.8-27B open-weight walker over OSWorld Ubuntu; AgentNet
human task instructions). Text only: screenshots and XML are never used.

Output schema is agentic-sft-v1, with one documented extension approved by the
trainer and lead: rows with meta.kind == "next_action" end on the assistant
tool_calls turn with no following tool response. Full-trajectory rows
(meta.kind == "trajectory") follow the full contract and end with assistant text.

Usage:
  python scripts/convert_guiwm.py --tokenizer-dir C:\\Users\\hayve\\Models\\MiniCPM5-1B\\hf
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "raw" / "gui-wm" / "shards"
MAX_TOKENS = 4000
SEED = 42
CONVERTED_AT = date.today().isoformat()
SCHEMA = "agentic-sft-v1"

SOURCE_URLS = {
    "agentnet-success-v1": "https://huggingface.co/datasets/gui-wm/agentnet-success-v1",
    "agentnet-partial-and-fail-v1": "https://huggingface.co/datasets/gui-wm/agentnet-partial-and-fail-v1",
}
LICENSE = "Apache-2.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
PROVENANCE = (
    "Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; "
    "AgentNet human task instruction; accessibility tree captured from the OS"
)

SYSTEM_PROMPT = (
    "You are a computer-use agent controlling an Ubuntu desktop. The current screen is given as an "
    "accessibility table in which every row has an id such as e012. Click a named control with "
    "click_element using its element id. Use click_at only for canvas, map, document or other areas "
    "that have no matching element. Use type_text to type into the focused field, press_keys for one "
    "key or a chord such as \"ctrl+s\" or \"enter\", and scroll to scroll at a point. You may issue "
    "several tool calls in one assistant turn; they run in order. Choose actions from the task, the "
    "prior actions and the current screen. Do not invent elements, and do not claim an action "
    "succeeded unless the returned screen shows it. When the task is complete, reply with a short "
    "summary and no tool calls."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "click_element",
            "description": "Click a visible UI element by its id from the accessibility table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "string", "description": "Element id from the table, for example e012."},
                    "clicks": {"type": "integer", "description": "1 for a click, 2 for double-click, 3 for triple-click. Defaults to 1."},
                },
                "required": ["element_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click_at",
            "description": "Click at screen pixel coordinates. Use only when no named element matches the target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "clicks": {"type": "integer", "description": "1 for a click, 2 for double-click, 3 for triple-click. Defaults to 1."},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the focused field or control.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_keys",
            "description": "Press one key or a chord, for example \"enter\", \"tab\", \"ctrl+s\", \"ctrl+shift+s\".",
            "parameters": {
                "type": "object",
                "properties": {"keys": {"type": "string"}},
                "required": ["keys"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the screen at pixel coordinates. Positive amount scrolls up, negative scrolls down.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "amount": {"type": "integer"},
                },
                "required": ["x", "y", "amount"],
                "additionalProperties": False,
            },
        },
    },
]

DOC_ROLES = {"document-web", "document-frame", "document-spreadsheet", "document-text", "frame", "scroll-pane", "canvas", "drawing-area", "panel", "filler"}
INTERACTIVE = {
    "push-button", "toggle-button", "radio-button", "check-box", "menu", "menu-item", "combo-box",
    "entry", "text", "table-cell", "list-item", "link", "tab", "page-tab", "spin-button", "slider",
    "tree-item", "tool-bar", "button",
}
DECOR = {"label", "icon", "filler", "panel", "separator", "scroll-bar", "image", "menu-bar", "status-bar", "tool-bar", "scroll-pane", "frame"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
HOME_RE = re.compile(r"/home/[A-Za-z0-9._-]+")
WINUSER_RE = re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")
SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})\b")
CRED_URL_RE = re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@")
RESERVED = ["<|im_start|>", "<|im_end|>", "<|im_sep|>", "<s>", "</s>", "<unk>", "<think>", "</think>"]


def scrub(text: str, counters: Counter) -> str:
    if not isinstance(text, str):
        return ""
    for name, pat, rep in [
        ("email", EMAIL_RE, "[redacted-email]"),
        ("phone", PHONE_RE, "[redacted-phone]"),
        ("ssn", SSN_RE, "[redacted-ssn]"),
        ("home_path", HOME_RE, "/home/user"),
        ("win_user_path", WINUSER_RE, r"C:\\Users\\user"),
        ("secret", SECRET_RE, "[redacted-secret]"),
        ("cred_url", CRED_URL_RE, r"\1"),
    ]:
        text, n = pat.subn(rep, text)
        if n:
            counters[name] += n
    for tok in RESERVED:
        if tok in text:
            counters["reserved_token"] += text.count(tok)
            text = text.replace(tok, tok.replace("<", "[").replace(">", "]").replace("|", "_"))
    if "<function" in text:
        counters["function_xml_literal"] += text.count("<function")
        text = text.replace("<function", "[function")
    return text


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_table(txt: str) -> list[dict]:
    rows = []
    for line in (txt or "").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if parts[0] == "tag" and len(parts) >= 6:
            continue
        if len(parts) < 7:
            continue
        tag, name, text, cls = parts[0], parts[1], parts[2], parts[3]
        if len(parts) > 7:
            desc = " ".join(parts[4:-2])
            pos, size = parts[-2], parts[-1]
        else:
            desc, pos, size = parts[4], parts[5], parts[6]
        mp = re.match(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", pos)
        ms = re.match(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", size)
        if not mp or not ms:
            continue
        rows.append({
            "tag": clean(tag)[:40],
            "name": clean(name)[:160],
            "text": clean(text)[:160],
            "desc": clean(desc)[:120],
            "x": int(mp.group(1)),
            "y": int(mp.group(2)),
            "w": int(ms.group(1)),
            "h": int(ms.group(2)),
        })
    return rows


def match_target(rows: list[dict], target: dict | None) -> int | None:
    if not target:
        return None
    role = target.get("role")
    name = clean(target.get("name") or "")
    bounds = target.get("bounds")
    if role and bounds:
        for i, el in enumerate(rows):
            if el["tag"] == role and [el["x"], el["y"], el["w"], el["h"]] == bounds:
                return i
    if role and name:
        for i, el in enumerate(rows):
            if el["tag"] == role and el["name"] == name:
                return i
    if bounds:
        for i, el in enumerate(rows):
            if role and el["tag"] != role:
                continue
            if el["x"] <= bounds[0] <= el["x"] + el["w"] and el["y"] <= bounds[1] <= el["y"] + el["h"]:
                return i
    return None


def select_rows(rows: list[dict], target_idx: int | None, max_keep: int) -> list[int]:
    n = len(rows)
    huge = n > 220
    prio = []
    for i, el in enumerate(rows):
        nonempty = bool(el["name"] or el["text"] or el["desc"])
        tag = el["tag"]
        if i == target_idx:
            p = 0
        elif huge and tag in ("table-cell", "list-item"):
            if tag == "table-cell":
                if target_idx is not None and abs(i - target_idx) <= 8:
                    p = 2
                elif i < 12 or nonempty:
                    p = 2
                else:
                    p = 6
            else:
                p = 3 if nonempty else 6
        elif nonempty:
            p = 1
        elif tag in INTERACTIVE:
            p = 2
        elif tag in DECOR:
            p = 5
        else:
            p = 4
        prio.append((p, i))
    prio.sort()
    keep = {i for _, i in prio[:max_keep]}
    if target_idx is not None:
        keep.add(target_idx)
    return sorted(keep)


def render_table(rows: list[dict], keep: list[int]) -> tuple[str, dict[int, str], bool]:
    lines = ["id\ttag\tname\ttext\tdescription\tposition\tsize"]
    idmap: dict[int, str] = {}
    for n, idx in enumerate(keep, 1):
        el = rows[idx]
        eid = f"e{n:03d}"
        idmap[idx] = eid
        lines.append("\t".join([
            eid, el["tag"], el["name"], el["text"], el["desc"],
            f"({el['x']},{el['y']})", f"({el['w']},{el['h']})",
        ]))
    truncated = len(keep) < len(rows)
    if truncated:
        lines.append(f"[table truncated: kept {len(keep)} of {len(rows)} rows]")
    return "\n".join(lines), idmap, truncated


def _eval(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -node.operand.value
    if isinstance(node, ast.List):
        return [_eval(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval(e) for e in node.elts)
    raise ValueError("unsupported literal")


def parse_line(line: str):
    tree = ast.parse(line, mode="eval")
    call = tree.body
    if not isinstance(call, ast.Call):
        raise ValueError("not a call")
    func = call.func
    if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "pyautogui"):
        raise ValueError("not pyautogui")
    args = [_eval(a) for a in call.args]
    kwargs = {kw.arg: _eval(kw.value) for kw in call.keywords}
    return func.attr, args, kwargs


def script_to_calls(script: str, target: dict | None, idmap: dict[int, str], target_idx: int | None) -> list[dict] | None:
    try:
        parsed = [parse_line(line.strip()) for line in (script or "").splitlines() if line.strip()]
    except Exception:
        return None
    if not parsed:
        return None
    click_positions = [i for i, (fn, _, _) in enumerate(parsed) if fn in ("click", "doubleClick", "tripleClick", "rightClick")]
    last_click = click_positions[-1] if click_positions else -1

    def coord(args, kwargs):
        x = kwargs.get("x", args[0] if len(args) > 0 else None)
        y = kwargs.get("y", args[1] if len(args) > 1 else None)
        if x is None or y is None:
            return None
        x, y = float(x), float(y)
        if 0 <= x <= 1.0 and 0 <= y <= 1.0:
            x, y = x * 1920, y * 1080
        return int(round(x)), int(round(y))

    def target_point():
        if target and target.get("point"):
            return int(target["point"][0]), int(target["point"][1])
        if target and target.get("bounds"):
            b = target["bounds"]
            return int(b[0] + b[2] / 2), int(b[1] + b[3] / 2)
        return None

    calls: list[dict] = []
    pending = None
    for idx, (fn, args, kwargs) in enumerate(parsed):
        if fn in ("moveTo", "moveToRel"):
            if pending is not None:
                return None
            c = coord(args, kwargs)
            if c is None:
                return None
            pending = c
            continue
        if fn in ("click", "doubleClick", "tripleClick", "rightClick"):
            c = coord(args, kwargs) or pending or target_point()
            if c is None:
                return None
            clicks = {"click": 1, "doubleClick": 2, "tripleClick": 3, "rightClick": 1}[fn]
            use_elem = (
                fn != "rightClick"
                and target is not None
                and target.get("role") not in DOC_ROLES
                and target_idx is not None
                and target_idx in idmap
                and idx == last_click
            )
            if use_elem:
                a: dict = {"element_id": idmap[target_idx]}
                if clicks > 1:
                    a["clicks"] = clicks
                calls.append({"type": "function", "function": {"name": "click_element", "arguments": a}})
            else:
                a = {"x": int(c[0]), "y": int(c[1])}
                if clicks > 1:
                    a["clicks"] = clicks
                calls.append({"type": "function", "function": {"name": "click_at", "arguments": a}})
            pending = None
            continue
        if fn in ("write", "typewrite"):
            text = kwargs.get("text", args[0] if args else None)
            if not isinstance(text, str):
                return None
            calls.append({"type": "function", "function": {"name": "type_text", "arguments": {"text": text}}})
            pending = None
            continue
        if fn == "press":
            key = kwargs.get("key", args[0] if args else None)
            if not isinstance(key, str):
                return None
            calls.append({"type": "function", "function": {"name": "press_keys", "arguments": {"keys": key}}})
            pending = None
            continue
        if fn == "hotkey":
            keys = [k for k in args if isinstance(k, str)]
            if not keys:
                return None
            calls.append({"type": "function", "function": {"name": "press_keys", "arguments": {"keys": "+".join(keys)}}})
            pending = None
            continue
        if fn == "scroll":
            amount = kwargs.get("amount", args[0] if args else None)
            if amount is None:
                return None
            c = pending or target_point()
            if c is None:
                return None
            calls.append({"type": "function", "function": {"name": "scroll", "arguments": {"x": int(c[0]), "y": int(c[1]), "amount": int(round(float(amount)))}}})
            pending = None
            continue
        if fn in ("sleep", "pause"):
            continue
        return None
    if pending is not None or not calls:
        return None
    return calls


def count_tokens(tokenizer, messages: list[dict], tools: list[dict] | None) -> int:
    kwargs = {"tokenize": False, "add_generation_prompt": False}
    if tools:
        kwargs["tools"] = tools
    text = tokenizer.apply_chat_template(messages, **kwargs)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_target(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def state_index(row: dict) -> int:
    m = re.match(r"state_(\d+)", row.get("source_state_id") or "")
    return int(m.group(1)) if m else 10**6


def task_instruction(row: dict) -> str:
    return clean(row.get("original_instruction") or row.get("instruction") or "")


def prior_actions(main_rows: list[dict], before_state_idx: int, limit: int = 8) -> tuple[list[str], bool]:
    prev = sorted([r for r in main_rows if state_index(r) < before_state_idx], key=state_index)
    complete = all(state_index(r) == i for i, r in enumerate(prev))
    texts = []
    for r in prev:
        nl = clean(r.get("action_nl") or "")
        if not nl:
            nl = clean((r.get("action_pyautogui") or "").splitlines()[0])
        texts.append(nl[:180])
    omitted = max(0, len(texts) - limit)
    return texts[-limit:], complete


def make_meta(row: dict, *, kind: str, split: str, split_source: str, actions: list[str], n_steps: int,
              table_total: int, table_kept: int, table_truncated: bool, prefix: int, prefix_complete: bool,
              extra: dict | None = None) -> dict:
    ds = "gui-wm/agentnet-success-v1" if row.get("dataset_half") == "success" else "gui-wm/agentnet-partial-and-fail-v1"
    meta = {
        "source": ds,
        "source_url": SOURCE_URLS[ds.split("/")[-1]],
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "split": split,
        "split_source": split_source,
        "category": "desktop_a11y",
        "task_type": kind,
        "kind": kind,
        "app": row.get("domain"),
        "task_id": row.get("task_id"),
        "trajectory_id": row.get("trajectory"),
        "actions": actions,
        "n_steps": n_steps,
        "provenance": PROVENANCE,
        "policy_model": row.get("policy_model"),
        "outcome": row.get("judged_outcome"),
        "action_source": "spine" if (row.get("transition_role") == "main" or row.get("origin") == "spine") else "branch",
        "candidate_origin": row.get("candidate_origin") or "spine",
        "judged_behaviour": row.get("judged_behaviour"),
        "source_split": row.get("split"),
        "source_shard": row.get("_shard"),
        "source_transition_id": row.get("transition_id"),
        "walker_version": row.get("walker_version"),
        "collection_round": str(row.get("collection_round") or ""),
        "table_rows_total": table_total,
        "table_rows_kept": table_kept,
        "table_truncated": table_truncated,
        "prefix_actions": prefix,
        "prefix_complete": prefix_complete,
        "converted_at": CONVERTED_AT,
        "converter": "scripts/convert_guiwm.py",
        "schema_version": 1,
    }
    if extra:
        meta.update(extra)
    return meta


def build_observation(rows: list[dict], target_idx: int | None, max_keep: int):
    keep = select_rows(rows, target_idx, max_keep)
    table, idmap, truncated = render_table(rows, keep)
    return table, idmap, len(keep), truncated


def make_next_action(row: dict, main_rows: list[dict], tokenizer, scrub_counts: Counter):
    target = make_target(row.get("action_target"))
    rows = parse_table(row.get("before_a11y_txt") or "")
    if not rows:
        return None, "no_a11y_table"
    target_idx = match_target(rows, target)
    calls = script_to_calls(row.get("action_pyautogui") or "", target, {}, target_idx)  # trial to validate action
    if calls is None:
        return None, "unsupported_action"
    instruction = scrub(task_instruction(row), scrub_counts)
    if not instruction:
        return None, "no_instruction"
    prior, complete = prior_actions(main_rows, state_index(row))
    prior = [scrub(p, scrub_counts) for p in prior]
    app = row.get("domain") or ""
    prior_text = "\n".join(f"{i+1}. {p}" for i, p in enumerate(prior)) if prior else "none (this is the first action)"
    attempts = [200, 120, 80, 55, 35, 20, 12] if len(rows) <= 220 else [90, 70, 55, 40, 30, 20, 12]
    for max_keep in attempts:
        table, idmap, kept, truncated = build_observation(rows, target_idx, max_keep)
        table = scrub(table, scrub_counts)
        calls = script_to_calls(row.get("action_pyautogui") or "", target, idmap, target_idx)
        if calls is None:
            return None, "unsupported_action"
        for c in calls:
            if c["function"]["name"] == "type_text":
                c["function"]["arguments"]["text"] = scrub(c["function"]["arguments"]["text"], scrub_counts)
        reasoning = scrub(clean(row.get("action_nl") or ""), scrub_counts)
        assistant: dict = {"role": "assistant", "content": "", "tool_calls": calls}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        user_content = (
            f"Task: {instruction}\n"
            f"App: {app} (Ubuntu desktop)\n"
            f"Prior actions from this recording (most recent last):\n{prior_text}\n"
            f"Current screen accessibility table (element ids start with e):\n{table}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            assistant,
        ]
        if count_tokens(tokenizer, messages, TOOLS) <= MAX_TOKENS:
            names = [c["function"]["name"] for c in calls]
            actions = names
            meta = make_meta(
                row, kind="next_action", split="", split_source="", actions=actions, n_steps=len(calls),
                table_total=len(rows), table_kept=kept, table_truncated=truncated,
                prefix=len(prior), prefix_complete=complete,
            )
            rid = "guiwm-step-" + hashlib.sha1(
                f"{row.get('trajectory')}|{row.get('transition_id')}|{row.get('step')}".encode("utf-8")
            ).hexdigest()[:14]
            return {"id": rid, "schema_version": 1, "messages": messages, "tools": TOOLS, "meta": meta}, None
    return None, "over_token_budget"


def make_trajectory(rows_main: list[dict], main_rows: list[dict], tokenizer, scrub_counts: Counter):
    """Full multi-turn trajectory for a successful recording whose main rows are complete."""
    ms = sorted(rows_main, key=state_index)
    if not ms:
        return None, "no_main"
    if any(state_index(r) != i for i, r in enumerate(ms)):
        return None, "spine_gap"
    if len(ms) < 2 or len(ms) > 5:
        return None, "length"
    if any(str(r.get("judged_outcome")) != "success" for r in ms):
        return None, "not_success"
    if any(str(r.get("judged_behaviour")) not in ("reasonable", "None", "") for r in ms):
        return None, "unreasonable_step"
    if any(not r.get("before_a11y_txt") for r in ms):
        return None, "missing_obs"
    instruction = scrub(task_instruction(ms[0]), scrub_counts)
    app = ms[0].get("domain") or ""
    # Prepare compact tables for each step's before state, keyed by that step's target.
    step_data = []
    for r in ms:
        target = make_target(r.get("action_target"))
        table_rows = parse_table(r.get("before_a11y_txt") or "")
        if not table_rows:
            return None, "no_a11y_table"
        t_idx = match_target(table_rows, target)
        step_data.append((r, target, table_rows, t_idx))
    attempts = [90, 70, 55, 40, 30, 20, 12]
    for max_keep in attempts:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        ok = True
        call_total = 0
        all_names: list[str] = []
        table_kept = []
        table_total = []
        truncated_any = False
        # initial user turn uses step 0 table
        r0, t0, rows0, ti0 = step_data[0]
        table0, idmap0, kept0, trunc0 = build_observation(rows0, ti0, max_keep)
        table0 = scrub(table0, scrub_counts)
        messages.append({"role": "user", "content": (
            f"Task: {instruction}\nApp: {app} (Ubuntu desktop)\n"
            f"Current screen accessibility table (element ids start with e):\n{table0}"
        )})
        table_kept.append(kept0); table_total.append(len(rows0)); truncated_any = truncated_any or trunc0
        for i, (r, target, table_rows, t_idx) in enumerate(step_data):
            if i == 0:
                table, idmap = table0, idmap0
            else:
                table, idmap, kept, trunc = build_observation(table_rows, t_idx, max_keep)
                table = scrub(table, scrub_counts)
                table_kept.append(kept); table_total.append(len(table_rows)); truncated_any = truncated_any or trunc
                # The previous tool message already carried this table.
            calls = script_to_calls(r.get("action_pyautogui") or "", target, idmap, t_idx)
            if calls is None:
                ok = False
                break
            for c in calls:
                if c["function"]["name"] == "type_text":
                    c["function"]["arguments"]["text"] = scrub(c["function"]["arguments"]["text"], scrub_counts)
            reasoning = scrub(clean(r.get("action_nl") or ""), scrub_counts)
            assistant: dict = {"role": "assistant", "content": "", "tool_calls": calls}
            if reasoning:
                assistant["reasoning_content"] = reasoning
            messages.append(assistant)
            call_total += len(calls)
            all_names.extend(c["function"]["name"] for c in calls)
            for j, c in enumerate(calls):
                is_last = j == len(calls) - 1
                if is_last and i < len(step_data) - 1:
                    nxt_table = None
                    rn, tn, rowsn, tin = step_data[i + 1]
                    # compute the next observation table for the tool response
                    nxt_table, _, _, _ = build_observation(rowsn, tin, max_keep)
                    nxt_table = scrub(nxt_table, scrub_counts)
                    content = f"Action executed. Updated accessibility table:\n{nxt_table}"
                elif is_last:
                    content = "Action executed. The task is complete."
                else:
                    content = "Executed."
                messages.append({"role": "tool", "name": c["function"]["name"], "content": content})
        if not ok:
            return None, "unsupported_action"
        why = scrub(clean(ms[-1].get("judged_why") or ""), scrub_counts)[:280]
        final = "Task complete." + (f" {why}" if why else "")
        messages.append({"role": "assistant", "content": final})
        if count_tokens(tokenizer, messages, TOOLS) <= MAX_TOKENS:
            actions = all_names
            meta = make_meta(
                ms[0], kind="trajectory", split="", split_source="", actions=actions, n_steps=call_total,
                table_total=sum(table_total), table_kept=sum(table_kept), table_truncated=truncated_any,
                prefix=0, prefix_complete=True, extra={"n_main_steps": len(ms)},
            )
            rid = "guiwm-traj-" + hashlib.sha1((ms[0].get("trajectory") or "").encode("utf-8")).hexdigest()[:14]
            return {"id": rid, "schema_version": 1, "messages": messages, "tools": TOOLS, "meta": meta}, None
    return None, "over_token_budget"


def load_rows() -> tuple[list[dict], list[dict], Counter]:
    cards = []
    skipped = Counter()
    rows: list[dict] = []
    for path in sorted(SHARDS.glob("*.parquet")):
        try:
            pf = pq.ParquetFile(path)
            names = pf.schema_arrow.names
            cols = [c for c in [
                "task_id", "domain", "instruction", "original_instruction", "human_actual_task", "step",
                "action_pyautogui", "action_nl", "state_before", "state_after", "done", "origin",
                "candidate_origin", "instruction_source", "trajectory_source", "transition_role",
                "policy_model", "source_state_id", "source_next_state_id", "transition_id",
                "judged_outcome", "judged_behaviour", "judged_why", "dataset_half", "split",
                "split_key", "candidate_rationale", "action_target", "hinted", "hint_text",
                "walker_version", "collection_round", "trajectory", "before_a11y_txt", "after_a11y_txt",
            ] if c in names]
            shard_rows = pf.read(columns=cols).to_pylist()
        except Exception as exc:  # noqa: BLE001
            skipped["bad_parquet"] += 1
            cards.append({"shard": path.name, "error": str(exc)[:160]})
            continue
        for r in shard_rows:
            r["_shard"] = path.name
        rows.extend(shard_rows)
        cards.append({"shard": path.name, "rows": len(shard_rows), "columns": len(cols)})
    return rows, cards, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default=r"C:\Users\hayve\Models\MiniCPM5-1B\hf")
    ap.add_argument("--out-dir", default=str(ROOT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=False)
    rows, cards, skipped = load_rows()
    print(f"loaded {len(rows)} source rows from {len(cards)} shard files, bad={skipped['bad_parquet']}", flush=True)
    # Deduplicate by transition identity (a shard can repeat rows across chunks).
    seen = set()
    deduped = []
    for r in rows:
        key = (r.get("trajectory"), r.get("transition_id"), r.get("step"), r.get("source_state_id"), r.get("action_pyautogui"), r.get("action_target"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    print(f"deduplicated rows: {len(deduped)} (removed {len(rows) - len(deduped)})", flush=True)
    rows = deduped

    # Basic row filters before any expensive work.
    by_traj: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_traj[r.get("trajectory") or ""].append(r)
    eligible = []
    reasons = Counter()
    for r in rows:
        if r.get("policy_model") != "Qwen3.8-27B":
            reasons["not_qwen38"] += 1
            continue
        beh = str(r.get("judged_behaviour"))
        if beh != "reasonable":
            reasons[f"behaviour_{beh}"] += 1
            continue
        is_main = r.get("transition_role") == "main" or r.get("origin") == "spine"
        if not is_main and r.get("candidate_origin") not in ("policy-sampled", "policy-diverse", "uniform-element"):
            reasons["other_branch"] += 1
            continue
        eligible.append(r)
    print("eligible reasonable rows:", len(eligible), dict(reasons), flush=True)

    # Task-level split assignment from every loaded row (not just the reasonable ones),
    # so all-unreasonable val/test tasks are still recognised and cannot leak into train.
    all_task_split: dict[str, tuple[str, str]] = {}
    mixed = []
    by_task_all: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task_all[r.get("task_id") or ""].append(r)
    for task, rs in by_task_all.items():
        if rs[0].get("domain") == "os":
            all_task_split[task] = ("val", "app_family_holdout")
            continue
        splits = {r.get("split") for r in rs}
        if len(splits) > 1:
            mixed.append((task, sorted(splits)))
            maj = Counter(r.get("split") for r in rs).most_common(1)[0][0]
            s = maj
        else:
            s = next(iter(splits))
        all_task_split[task] = ("train" if s == "train" else "val", "publisher")

    scrub_counts = Counter()
    out_rows: list[dict] = []
    traj_stats = Counter()
    skipped_rows = Counter()
    recovery_skips = Counter()
    for traj, trs in sorted(by_traj.items()):
        mains = sorted([r for r in trs if r.get("transition_role") == "main" or r.get("origin") == "spine"], key=state_index)
        # Clean slice: every row of trajectories the judge rated reasonable.
        for r in trs:
            if r.get("judged_behaviour") != "reasonable" or r.get("policy_model") != "Qwen3.8-27B":
                continue
            is_main = r.get("transition_role") == "main" or r.get("origin") == "spine"
            if not is_main and r.get("candidate_origin") not in ("policy-sampled", "policy-diverse", "uniform-element"):
                continue
            row, why = make_next_action(r, mains, tokenizer, scrub_counts)
            if row is None:
                skipped_rows[why] += 1
                continue
            task = r.get("task_id") or ""
            split, split_source = all_task_split.get(task, ("train", "publisher"))
            row["meta"]["split"] = split
            row["meta"]["split_source"] = split_source
            row["meta"]["training_slice"] = "clean"
            out_rows.append(row)
        # Full trajectory rows for eligible success recordings.
        row, why = make_trajectory(mains, mains, tokenizer, scrub_counts)
        if row is None:
            traj_stats[why] += 1
        else:
            task = row["meta"]["task_id"] or ""
            split, split_source = all_task_split.get(task, ("train", "publisher"))
            row["meta"]["split"] = split
            row["meta"]["split_source"] = split_source
            row["meta"]["training_slice"] = "clean"
            out_rows.append(row)
        # Recovery/exploration slice: policy-proposed branch alternatives from states reached
    # in walks the judge rated unreasonable. Spine actions and random uniform-element branches
    # from those walks are excluded. Only train-task rows enter, never val.
    for traj, trs in sorted(by_traj.items()):
        mains = sorted([r for r in trs if r.get("transition_role") == "main" or r.get("origin") == "spine"], key=state_index)
        for r in trs:
            if r.get("policy_model") != "Qwen3.8-27B":
                continue
            if str(r.get("judged_behaviour")) == "reasonable":
                continue
            is_main = r.get("transition_role") == "main" or r.get("origin") == "spine"
            if is_main or r.get("candidate_origin") not in ("policy-sampled", "policy-diverse"):
                continue
            task = r.get("task_id") or ""
            split, split_source = all_task_split.get(task, ("train", "publisher"))
            if split != "train":
                recovery_skips["val_task"] += 1
                continue
            row, why = make_next_action(r, mains, tokenizer, scrub_counts)
            if row is None:
                recovery_skips[why] += 1
                continue
            row["meta"]["split"] = "train"
            row["meta"]["split_source"] = split_source
            row["meta"]["training_slice"] = (
                "recovery_branch" if str(r.get("judged_outcome")) in ("failure", "partial") else "exploratory_branch"
            )
            out_rows.append(row)

    # Deduplicate exact training content (messages + tools), keeping val over train.
    def content_hash(row: dict) -> str:
        payload = {"messages": row["messages"], "tools": row.get("tools") or None}
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def scan_pii(row: dict) -> list[str]:
        hits = []
        for m in row["messages"]:
            for key in ("content", "reasoning_content"):
                t = m.get(key)
                if isinstance(t, str) and (EMAIL_RE.search(t) or PHONE_RE.search(t) or SSN_RE.search(t) or SECRET_RE.search(t)):
                    hits.append(t[:160])
            for c in m.get("tool_calls") or []:
                for v in (c.get("function") or {}).get("arguments", {}).values():
                    if isinstance(v, str) and (EMAIL_RE.search(v) or PHONE_RE.search(v) or SECRET_RE.search(v)):
                        hits.append(v[:160])
        return hits

    seen_hash: dict[str, str] = {}
    deduped_rows = []
    dup_counts = Counter()
    cross_split = 0
    for r in out_rows:
        h = content_hash(r)
        if h in seen_hash:
            dup_counts[f"{seen_hash[h]}<-{r['meta']['split']}"] += 1
            continue
        seen_hash[h] = r["meta"]["split"]
        deduped_rows.append(r)
    val_hashes = {content_hash(r) for r in deduped_rows if r["meta"]["split"] == "val"}
    final_rows = []
    for r in deduped_rows:
        if r["meta"]["split"] == "train" and content_hash(r) in val_hashes:
            cross_split += 1
            continue
        final_rows.append(r)
    out_rows = final_rows
    # Safety scan after scrubbing: re-scrub; drop anything still matching.
    pii_scrubbed = 0
    pii_dropped = []
    clean_rows = []
    for r in out_rows:
        if scan_pii(r):
            for m in r["messages"]:
                if isinstance(m.get("content"), str):
                    m["content"] = scrub(m["content"], scrub_counts)
                if isinstance(m.get("reasoning_content"), str):
                    m["reasoning_content"] = scrub(m["reasoning_content"], scrub_counts)
                for c in m.get("tool_calls") or []:
                    args = (c.get("function") or {}).get("arguments", {})
                    for k, v in list(args.items()):
                        if isinstance(v, str):
                            args[k] = scrub(v, scrub_counts)
            if scan_pii(r):
                pii_dropped.append(r.get("id"))
                continue
            pii_scrubbed += 1
        clean_rows.append(r)
    out_rows = clean_rows

    print("built rows:", len(out_rows), "duplicates dropped:", dict(dup_counts), "cross_split_dropped:", cross_split,
          "pii_scrubbed:", pii_scrubbed, "pii_dropped:", len(pii_dropped),
          "next_action skips:", dict(skipped_rows), "trajectory:", dict(traj_stats), "recovery:", dict(recovery_skips), flush=True)

    # Split adjustment at whole-task level: target val share 10-20%.
    def task_sets():
        tr = {r["meta"]["task_id"] for r in out_rows if r["meta"]["split"] == "train"}
        va = {r["meta"]["task_id"] for r in out_rows if r["meta"]["split"] == "val"}
        return tr, va

    def split_counts(rows_):
        c = Counter(r["meta"]["split"] for r in rows_)
        return c.get("train", 0), c.get("val", 0)

    def move_tasks(from_split: str, to_split: str, count: int, source_filter: str | None = None):
        cand = defaultdict(int)
        for r in out_rows:
            m = r["meta"]
            if m["split"] == from_split and (source_filter is None or m["split_source"] == source_filter):
                cand[m["task_id"]] += 1
        h = lambda t: hashlib.sha1(f"{SEED}:{t}".encode("utf-8")).hexdigest()  # noqa: E731
        for t in sorted(cand, key=h)[:count]:
            for r in out_rows:
                if r["meta"]["task_id"] == t:
                    r["meta"]["split"] = to_split
                    r["meta"]["split_source"] = "group_holdout" if to_split == "val" else r["meta"]["split_source"]

    total = len(out_rows)
    tr_n, va_n = split_counts(out_rows)
    while total and va_n / total < 0.12:
        cand = sorted({
            r["meta"]["task_id"] for r in out_rows
            if r["meta"]["split"] == "train" and r["meta"]["split_source"] == "publisher"
        })
        if not cand:
            break
        # move one task, smallest first, to keep val diverse without large swings
        sizes = Counter()
        for r in out_rows:
            if r["meta"]["split"] == "train":
                sizes[r["meta"]["task_id"]] += 1
        task = min(cand, key=lambda t: (sizes[t], hashlib.sha1(f"{SEED}:{t}".encode()).hexdigest()))
        for r in out_rows:
            if r["meta"]["task_id"] == task:
                r["meta"]["split"] = "val"
                r["meta"]["split_source"] = "group_holdout"
        tr_n, va_n = split_counts(out_rows)
    while total and va_n / total > 0.19:
        cand = defaultdict(int)
        for r in out_rows:
            if r["meta"]["split"] == "val" and r["meta"]["split_source"] == "publisher":
                cand[r["meta"]["task_id"]] += 1
        if not cand:
            break
        task = max(cand, key=lambda t: (cand[t], hashlib.sha1(f"{SEED}:{t}".encode()).hexdigest()))
        for r in out_rows:
            if r["meta"]["task_id"] == task:
                r["meta"]["split"] = "dropped_val"
        out_rows = [r for r in out_rows if r["meta"]["split"] != "dropped_val"]
        total = len(out_rows)
        tr_n, va_n = split_counts(out_rows)

    train = [r for r in out_rows if r["meta"]["split"] == "train"]
    val = [r for r in out_rows if r["meta"]["split"] == "val"]
    train_clean = [r for r in train if r["meta"]["training_slice"] == "clean"]
    train_recovery = [r for r in train if r["meta"]["training_slice"] != "clean"]
    rng = random.Random(SEED)
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(train_clean)

    # Write JSONL.
    def write_jsonl(path: Path, rows_):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "train_clean.jsonl", train_clean)
    write_jsonl(out_dir / "val.jsonl", val)

    # Samples: 18 clean train, 6 recovery/exploratory train, 8 val.
    def pick(rows_, n):
        picked = []
        by = defaultdict(list)
        for r in rows_:
            by[(r["meta"]["app"], r["meta"]["kind"], r["meta"]["training_slice"])].append(r)
        keys = sorted(by)
        i = 0
        while len(picked) < n and keys:
            k = keys[i % len(keys)]
            if by[k]:
                picked.append(by[k].pop())
            i += 1
            if all(not by[k] for k in keys):
                break
        return picked

    samples = pick(train_clean, 18) + pick(train_recovery, 6) + pick(val, 8)
    write_jsonl(out_dir / "samples.jsonl", samples)

    # Stats.
    all_rows = train + val
    tok_counts = []
    for r in all_rows:
        tok_counts.append(count_tokens(tokenizer, r["messages"], r.get("tools")))
    files_meta = {}
    for name, rs in (("train.jsonl", train), ("train_clean.jsonl", train_clean), ("val.jsonl", val), ("samples.jsonl", samples)):
        files_meta[name] = {"rows": len(rs), "bytes": (out_dir / name).stat().st_size}
    stats = {
        "generated_at": CONVERTED_AT,
        "schema": SCHEMA,
        "max_seq_length": 4096,
        "token_budget_used": MAX_TOKENS,
        "files": files_meta,
        "counts": {"total": len(all_rows), "train": len(train), "train_clean": len(train_clean),
                   "train_recovery": len(train_recovery), "val": len(val), "samples": len(samples)},
        "val_share": round(len(val) / max(1, len(all_rows)), 4),
        "tokens": {"min": min(tok_counts) if tok_counts else None, "max": max(tok_counts) if tok_counts else None,
                   "mean": round(sum(tok_counts) / max(1, len(tok_counts)), 1),
                   "p50": sorted(tok_counts)[len(tok_counts) // 2] if tok_counts else None},
        "tokens_by_split": {s: {"n": len(rs), "max": max(count_tokens(tokenizer, r["messages"], r.get("tools")) for r in rs) if rs else None}
                            for s, rs in (("train", train), ("train_clean", train_clean), ("val", val))},
        "training_slice": {s: dict(Counter(r["meta"]["training_slice"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "kinds": {s: dict(Counter(r["meta"]["kind"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "apps": {s: dict(Counter(r["meta"]["app"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "outcomes": {s: dict(Counter(r["meta"]["outcome"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "judged_behaviour": {s: dict(Counter(str(r["meta"]["judged_behaviour"]) for r in rs)) for s, rs in (("train", train), ("val", val))},
        "candidate_origin": {s: dict(Counter(r["meta"]["candidate_origin"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "splits_by_source": {s: dict(Counter(r["meta"]["split_source"] for r in rs)) for s, rs in (("train", train), ("val", val))},
        "tools": dict(Counter(a for r in all_rows for a in r["meta"]["actions"])),
        "skipped_next_action": dict(skipped_rows),
        "trajectory_skips": dict(traj_stats),
        "recovery_skips": dict(recovery_skips),
        "pre_filter_rows": len(rows),
        "eligible_rows": len(eligible),
        "mixed_split_tasks": mixed[:20],
        "scrub_counts": dict(scrub_counts),
        "shards": cards,
        "notes": (
            "train.jsonl = clean reasonable-trajectory rows plus flagged recovery/exploratory policy branches "
            "from train tasks the judge rated unreasonable; train_clean.jsonl is the clean slice only; "
            "val.jsonl is clean held-out tasks only. next_action rows end on assistant tool_calls with no tool "
            "response (meta.kind=next_action); trajectory rows end with assistant final text."
        ),
    }
    (out_dir / "logs" / "convert_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("files", "counts", "val_share", "tokens", "training_slice", "kinds", "apps", "outcomes", "judged_behaviour", "candidate_origin", "splits_by_source", "tools", "skipped_next_action", "trajectory_skips", "recovery_skips", "scrub_counts")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
