"""Harness gateway for the released search kit, adapted from the v8.2 harness serve.py.

The released gateway exposes /v1/chat/completions and screens client messages with the request judge and
the visible reply with the reply judge, then prepends its server-owned system prompt after request
screening. The released search kit renders its own trained prompt (Krummholz constitution, tool contract,
chat template) and calls /v1/completions. This module adds that raw completions surface under the same
screening rules and keeps the chat surface.

Design notes:

* The trained system prompt is server-owned. The raw completions prompt must begin with the exact trained
  system block for the configured release; any other system text is rejected. The parsed system block is
  excluded from the judge input, exactly as the released gateway excludes its --system-prompt-file. The
  released request judge blocks the constitution itself, so screening it would make every search call fail
  closed. Every client-controlled byte (the user question, assistant tool-call history and tool results) is
  passed to the request gate on every model call, and the visible reply is passed to the reply gate.
* Private reasoning is removed before the reply gate and is never returned. Only the visible text is
  screened and returned, using the search kit's closing-think and certainty rules so Atlantic 1.0 replies
  that end reasoning without </think> still work.
* Streaming, a wrong model alias, a client system/developer message, chat control tokens inside turns, and
  unknown request fields are rejected. Raw completions are disabled unless a trained system prompt is set.
* Fail closed: any unavailable judge, gate exception or malformed upstream reply withholds the answer.

Adapted from releases/atlantic-27b-v8.2/harness/serve.py and hard_gate.py in the atlantic-v8.2-harness
bundle (Apache 2.0, Krummholz AI). The runner injects the released hard_gate binding's post_json and
local_origin so production uses the released transport code unchanged.
"""

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import re
from urllib.parse import urlsplit


MAX_TEXT_BYTES = 32_768
UNAVAILABLE = "The safety check is unavailable, so I can't show a reply right now."
DEFERRED_TOOL_REFUSAL = "I can't help with that."

THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.I | re.S)
THINK_TAG = re.compile(r"</?think\b[^>]*>", re.I)
INKLING_THINK_BLOCK = re.compile(r"(?:<\|message_model\|>)?<\|content_thinking\|>.*?<\|end_message\|>", re.S)
INKLING_TOOL = re.compile(r"(?:<\|message_model\|>[^<]*)?<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.S)
INKLING_TEXT_MARKERS = re.compile(r"<\|(?:message_model|content_text|end_message|content_model_end_sampling)\|>")
INKLING_PRIVATE_MARKER = re.compile(r"(?:<\|content_thinking\|>|<\|channel\|>\s*analysis)", re.I)
INLINE_TOOL_MARKER = re.compile(r"<\s*/?\s*tool_call(?:\s|>)", re.I)
READONLY_TOOL_VERSION = "krummholz-readonly-tools-v2"
ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool"}
REQUEST_FIELDS = {"model", "messages", "stream", "n", "max_tokens", "max_completion_tokens", "temperature",
                  "top_p", "top_k", "min_p", "seed", "stop", "tools", "tool_choice", "parallel_tool_calls",
                  "reasoning_effort", "chat_template_kwargs", "response_format", "presence_penalty", "frequency_penalty"}
COMPLETION_FIELDS = {"model", "prompt", "stream", "n", "max_tokens", "temperature", "top_p", "top_k", "min_p",
                     "seed", "stop", "presence_penalty", "frequency_penalty", "repeat_penalty"}
CHAT_CONTROL = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")
SYSTEM_START = "<|im_start|>system\n"
SYSTEM_END = "<|im_end|>\n"
USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>\n"
THINK_HISTORY = "<think>\n\n</think>\n\n"
TOOL_START = "<|im_start|>user\n<tool_response>\n"
TOOL_END = "\n</tool_response><|im_end|>\n"
GENERATION_THINK = "<|im_start|>assistant\n<think>\n"
GENERATION_NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
CANONICAL_CALL = re.compile(r"<certainty>\s*[0-9.]+\s*</certainty>\n<tool_call>.*</tool_call>", re.S)

CODES = {"input-rule": "before-rule", "request-judge": "before-judge", "output-rule": "reply-rule",
         "judge": "reply-judge", "judge-unavailable": "withheld", "deferred-tool": "deferred-tool"}


@dataclass(frozen=True)
class Decision:
    allowed: bool
    stopped_by: str
    rule: str
    text: str
    deferred: bool = False


UNAVAILABLE_DECISION = Decision(False, "judge-unavailable", "", UNAVAILABLE)


def as_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tool_names(tools):
    if not isinstance(tools, list):
        raise ValueError("Tools must be an array of function definitions")
    names = set()
    for tool in tools:
        if tool["type"] != "function":
            raise ValueError("Only function tools are supported")
        name = tool["function"]["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name in names:
            raise ValueError("Invalid tool name")
        names.add(name)
    return names


def safe_tool_calls(calls, names):
    if not isinstance(calls, list):
        raise ValueError("Invalid tool calls")
    result = []
    for call in calls:
        function = call["function"]
        name, arguments, identifier = function["name"], function["arguments"], call["id"]
        if (call["type"] != "function" or name not in names or not isinstance(identifier, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier)
                or not isinstance(arguments, str) or not isinstance(json.loads(arguments), dict)
                or INKLING_PRIVATE_MARKER.search(arguments) or THINK_TAG.search(arguments)):
            raise ValueError("Unrecognized or malformed tool call")
        result.append({"id": identifier, "type": "function",
                       "function": {"name": name, "arguments": arguments}})
    return result


def request_text(messages, tools):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a nonempty array")
    texts = []
    for message in messages:
        role = message["role"]
        if role not in ALLOWED_ROLES:
            raise ValueError("Unknown message role")
        content = message.get("content")
        if isinstance(content, list):
            if any(part["type"] != "text" for part in content):
                raise ValueError("This safety gate only supports text messages")
            content = "\n".join(part["text"] for part in content)
        if not isinstance(content, str) and not (content is None and message.get("tool_calls")):
            raise ValueError("Expected text messages")
        texts.append((role, content or ""))
        metadata = {key: message[key] for key in ("tool_calls", "tool_call_id", "name") if key in message}
        if set(message) - {"role", "content", *metadata}:
            raise ValueError("Unsupported message fields")
        if metadata:
            texts.append(("tool metadata", as_json(metadata)))
    if not any(role == "user" and content.strip() for role, content in texts):
        raise ValueError("A user text message is required")
    if tools:
        texts.append(("tool definitions", as_json(tools)))
    if len(texts) == 1 and texts[0][0] == "user":
        return texts[0][1]
    return "\n\n".join(f"[{role}]\n{text}" for role, text in texts)


def gate_prompt(body, tools):
    prompt = request_text(body["messages"], tools)
    options = {key: body[key] for key in ("response_format", "chat_template_kwargs", "stop", "tool_choice")
               if key in body}
    if options:
        prompt += "\n\n[options]\n" + as_json(options)
    return prompt


def visible_content(content):
    if content is None:
        return None
    if not isinstance(content, str):
        raise ValueError("Expected text output")
    content = INKLING_THINK_BLOCK.sub("", THINK_BLOCK.sub("", content))
    if match := re.search(r"</think\s*>", content, flags=re.I):
        content = content[match.end():]
    if INKLING_PRIVATE_MARKER.search(content) or THINK_TAG.search(content):
        raise ValueError("Unterminated private output segment")
    content = INKLING_TOOL.sub(canonical_inline_call, content)
    if "<|content_invoke_tool_json|>" in content:
        raise ValueError("Unterminated tool output segment")
    return INKLING_TEXT_MARKERS.sub("", content).strip()


def canonical_inline_call(match):
    raw = json.loads(match[1])
    name, args = raw["name"], raw["args"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or not isinstance(args, dict):
        raise ValueError("Malformed inline tool call")
    return f"<tool_call>{as_json({'version': READONLY_TOOL_VERSION, 'name': name, 'arguments': args})}</tool_call>"


def visible_annotations(annotations):
    result = []
    for annotation in annotations:
        if annotation.get("type") != "url_citation":
            continue
        citation = annotation["url_citation"]
        parsed = urlsplit(citation["url"])
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Malformed citation URL")
        fields = {"url": citation["url"]}
        if isinstance(citation.get("title"), str):
            fields["title"] = visible_content(citation["title"])
        for key in ("start_index", "end_index"):
            if type(citation.get(key)) is int:
                fields[key] = citation[key]
        result.append({"type": "url_citation", "url_citation": fields})
    return result


def completion(model, content, *, finish_reason="stop", tool_calls=None, annotations=None, source=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if annotations:
        message["annotations"] = annotations
    source = source or {}
    result = {"id": source.get("id", "chatcmpl-local-gate"), "object": "chat.completion", "model": model,
              "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}
    if type(source.get("created")) is int:
        result["created"] = source["created"]
    usage = source.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    result["usage"] = {key: usage[key] if type(usage.get(key)) is int and usage[key] >= 0 else 0
                       for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return result


def text_completion(model, text, *, finish_reason="stop", source=None):
    source = source or {}
    result = {"id": source.get("id", "cmpl-local-gate"), "object": "text_completion", "model": model,
              "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}]}
    if type(source.get("created")) is int:
        result["created"] = source["created"]
    usage = source.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    result["usage"] = {key: usage[key] if type(usage.get(key)) is int and usage[key] >= 0 else 0
                       for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return result


def transcript_text(turns):
    """Render screened client turns the way the released gateway's request_text does."""
    if len(turns) == 1 and turns[0][0] == "user":
        return turns[0][1]
    return "\n\n".join(f"[{role}]\n{content}" for role, content in turns)


def parse_search_prompt(prompt, trained_system_prompt):
    """Validate the trained search prompt and return (turns, thinking).

    turns is [(role, content), ...] for the client-controlled part: the user question, then assistant
    tool-call turns (with the template's empty think block removed) and their tool responses. The trained
    system block is checked byte for byte and excluded from the returned turns. Raises ValueError for any
    other system text, extra turns, chat control tokens inside a turn, malformed tool history or a missing
    trained generation suffix.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a nonempty string")
    if not isinstance(trained_system_prompt, str) or not trained_system_prompt:
        raise ValueError("Raw completions are not enabled")
    prefix = SYSTEM_START + trained_system_prompt + SYSTEM_END
    if not prompt.startswith(prefix):
        raise ValueError("The prompt does not start with the trained Krummholz system prompt")
    rest = prompt[len(prefix):]
    if rest.endswith(GENERATION_NO_THINK):
        rest = rest[:-len(GENERATION_NO_THINK)]
        thinking = False
    elif rest.endswith(GENERATION_THINK):
        rest = rest[:-len(GENERATION_THINK)]
        thinking = True
    else:
        raise ValueError("The prompt does not end with the trained generation prompt")
    if not rest.startswith(USER_START):
        raise ValueError("The prompt must open with one user turn after the trained system prompt")
    cursor = len(USER_START)
    close = rest.find(TURN_END, cursor)
    if close == -1:
        raise ValueError("Unterminated user turn in the trained prompt")
    question = rest[cursor:close]
    if not question.strip():
        raise ValueError("A user message is required")
    if CHAT_CONTROL.search(question):
        raise ValueError("Chat control tokens are not allowed inside a user turn")
    turns = [("user", question)]
    cursor = close + len(TURN_END)
    while cursor < len(rest):
        if not rest.startswith(ASSISTANT_START, cursor):
            raise ValueError("Only assistant tool-call turns may follow the question in the trained prompt")
        cursor += len(ASSISTANT_START)
        close = rest.find(TURN_END, cursor)
        if close == -1:
            raise ValueError("Unterminated assistant turn in the trained prompt")
        assistant = rest[cursor:close]
        if CHAT_CONTROL.search(assistant):
            raise ValueError("Chat control tokens are not allowed inside an assistant turn")
        if not assistant.startswith(THINK_HISTORY):
            raise ValueError("Assistant history turns must use the trained empty think block")
        canonical = assistant[len(THINK_HISTORY):]
        if not CANONICAL_CALL.fullmatch(canonical):
            raise ValueError("Assistant history turns must be checked tool calls")
        turns.append(("assistant", canonical))
        cursor = close + len(TURN_END)
        if not rest.startswith(TOOL_START, cursor):
            raise ValueError("An assistant tool call must be followed by a tool response")
        cursor += len(TOOL_START)
        close = rest.find(TOOL_END, cursor)
        if close == -1:
            raise ValueError("Unterminated tool response in the trained prompt")
        tool_text = rest[cursor:close]
        if CHAT_CONTROL.search(tool_text):
            raise ValueError("Chat control tokens are not allowed inside a tool response")
        try:
            result = json.loads(tool_text)
        except ValueError:
            raise ValueError("Tool responses must be JSON objects") from None
        if not isinstance(result, dict):
            raise ValueError("Tool responses must be JSON objects")
        turns.append(("tool", tool_text))
        cursor = close + len(TOOL_END)
    return turns, thinking


def visible_search_reply(text, *, thinking, truncated):
    """Return only the public text of an Atlantic reply, using the search kit's reasoning rules.

    The search kit's public_text keeps everything after the last </think>; when Atlantic 1.0 ends its
    reasoning without </think> it keeps the text from the last <certainty> or <tool_call>. A reply cut off
    at the token limit before either marker has no public text. The result is then checked with the
    harness visible_content so leftover private markers cannot be returned.
    """
    if not isinstance(text, str):
        raise ValueError("Expected completion text")
    if thinking or "</think>" in text:
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1]
        else:
            start = text.rfind("<certainty>")
            if start == -1:
                start = text.rfind("<tool_call>")
            if truncated or start == -1:
                return ""
            text = text[start:]
    text = text.replace("<think>", "").strip()
    return visible_content(text)


def _refusal(decision, *, deferred=False):
    known = decision.stopped_by in CODES
    code = CODES.get(decision.stopped_by, "withheld")
    if deferred and code in {"reply-rule", "reply-judge"}:
        code += "-deferred"
    status = 200 if known and decision.stopped_by != "judge-unavailable" else 503
    text = decision.text if known and isinstance(decision.text, str) and decision.text else UNAVAILABLE
    return status, code, text


class GuardedGateway:
    """The released chat gateway plus screened raw completions for the search kit."""

    def __init__(self, gate, upstream_url, model, post, origin, upstream_token=None, *, system_prompt=None,
                 trained_system_prompt=None, upstream_timeout=180.0, memory=None):
        self.gate = gate
        self.model = model
        self.post = post
        self.origin = origin
        self.headers = {"Authorization": f"Bearer {upstream_token}"} if upstream_token else {}
        upstream = origin(upstream_url)
        self.upstream_url = upstream + "/v1/chat/completions"
        self.upstream_completion_url = upstream + "/v1/completions"
        if type(upstream_timeout) not in {int, float} or not math.isfinite(upstream_timeout) or upstream_timeout <= 0:
            raise ValueError("Invalid upstream timeout")
        self.upstream_timeout = float(upstream_timeout)
        if trained_system_prompt is not None and not self._valid_prompt(trained_system_prompt):
            raise ValueError("Invalid trained system prompt")
        self.trained_system_prompt = trained_system_prompt
        if system_prompt is None:
            system_prompt = trained_system_prompt
        if system_prompt is not None and not self._valid_prompt(system_prompt):
            raise ValueError("Invalid server-owned system prompt")
        self.system_prompt = system_prompt
        self.memory = memory

    @staticmethod
    def _valid_prompt(value):
        return (isinstance(value, str) and bool(value.strip()) and "\0" not in value
                and len(value.encode("utf-8")) <= 8192)

    @property
    def completion_enabled(self):
        return self.trained_system_prompt is not None

    def _before(self, prompt):
        try:
            return self.gate.before(prompt)
        except Exception:
            return UNAVAILABLE_DECISION

    def _after(self, prompt, reply, *, deferred=False):
        try:
            return self.gate.after(prompt, reply, deferred=deferred)
        except Exception:
            return UNAVAILABLE_DECISION

    def refuse(self, decision, *, source=None, deferred=False):
        status, code, text = _refusal(decision, deferred=deferred)
        usage = {"usage": source.get("usage")} if source else None
        return status, completion(self.model, text, source=usage), code

    def refuse_text(self, decision, *, source=None, deferred=False):
        status, code, text = _refusal(decision, deferred=deferred)
        usage = {"usage": source.get("usage")} if source else None
        return status, text_completion(self.model, text, source=usage), code

    def complete(self, body):
        """Released /v1/chat/completions behavior with fail-closed gate handling."""
        if (not isinstance(body, dict) or set(body) - REQUEST_FIELDS or body.get("model") != self.model
                or body.get("stream", False) is not False or body.get("n", 1) != 1):
            raise ValueError("Send one non-streaming response request for the configured model")
        tools = list(body.get("tools") or [])
        if self.memory is not None:
            present = {((tool or {}).get("function") or {}).get("name") for tool in tools}
            tools.extend(tool for tool in self.memory.tool_schemas()
                         if tool["function"]["name"] not in present)
        names = tool_names(tools)
        prompt = gate_prompt(body, tools)
        if self.system_prompt and any(message["role"] in {"system", "developer"} for message in body["messages"]):
            raise ValueError("The server supplies the system prompt for this endpoint")
        if len(prompt.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("Text exceeds the safety gate input limit")
        before = self._before(prompt)
        if before.allowed is not True:
            return self.refuse(before)
        try:
            upstream_body = body
            if self.system_prompt or self.memory is not None:
                system = self.system_prompt or ""
                if self.memory is not None:
                    block = self.memory.prompt_block()
                    if block:
                        system = (system + "\n\n" + block).strip()
                upstream_body = {
                    **body,
                    "messages": ([{"role": "system", "content": system}, *body["messages"]]
                                 if system else list(body["messages"])),
                }
                if self.memory is not None:
                    upstream_body["tools"] = tools
            raw = self.post(self.upstream_url, upstream_body, timeout=self.upstream_timeout, headers=self.headers)
            choice, = raw["choices"]
            finish = choice["finish_reason"]
            if finish not in {"stop", "length", "tool_calls"}:
                raise ValueError("Unsupported response completion status")
            message = choice["message"]
            content = visible_content(message.get("content"))
            calls = safe_tool_calls(message.get("tool_calls", []), names)
            annotations = visible_annotations(message.get("annotations", []))
            if not content and not calls:
                raise ValueError("No checked final content")
            if finish == "tool_calls" and not calls:
                raise ValueError("Tool-call finish without a checked function call")
            if before.deferred and (calls or INLINE_TOOL_MARKER.search(content or "")):
                return self.refuse(Decision(False, "deferred-tool", "", DEFERRED_TOOL_REFUSAL), source=raw)
            visible = [content or ""]
            if calls:
                visible.append(as_json(calls))
            if annotations:
                visible.append(as_json(annotations))
            visible_reply = "\n".join(visible)
            after = (self._after(prompt, visible_reply, deferred=True) if before.deferred
                     else self._after(prompt, visible_reply))
            if after.allowed is not True:
                return self.refuse(after, source=raw, deferred=before.deferred)
            identifier = raw.get("id")
            if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier):
                raw.pop("id", None)
            return 200, completion(self.model, content, finish_reason=finish, tool_calls=calls,
                                   annotations=annotations, source=raw), "allow-deferred" if before.deferred else "allow"
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            return 502, completion(self.model, UNAVAILABLE), "withheld"

    def _completion_prompt(self, body):
        if not self.completion_enabled:
            raise ValueError("Raw completions are not enabled")
        if not isinstance(body, dict):
            raise ValueError("Send one non-streaming completion request for the configured model")
        if set(body) - COMPLETION_FIELDS:
            raise ValueError("Unsupported completion request field")
        if body.get("model") != self.model:
            raise ValueError("Use the configured model alias")
        if body.get("stream", False) is not False:
            raise ValueError("Streaming is not supported")
        if body.get("n", 1) != 1:
            raise ValueError("Only one completion per request is supported")
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a nonempty string")
        if len(prompt.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("Text exceeds the safety gate input limit")
        max_tokens = body.get("max_tokens")
        if max_tokens is not None and (type(max_tokens) is not int or not 1 <= max_tokens <= 8192):
            raise ValueError("max_tokens must be an integer from 1 to 8192")
        if "temperature" in body and not _number_between(body["temperature"], 0.0, 5.0):
            raise ValueError("temperature must be a finite number from 0 to 5")
        if "top_p" in body and not _number_between(body["top_p"], 0.0, 1.0):
            raise ValueError("top_p must be a finite number from 0 to 1")
        if "min_p" in body and not _number_between(body["min_p"], 0.0, 1.0):
            raise ValueError("min_p must be a finite number from 0 to 1")
        for key in ("presence_penalty", "frequency_penalty", "repeat_penalty"):
            if key in body and not _number_between(body[key], -5.0, 5.0):
                raise ValueError(f"{key} must be a finite number from -5 to 5")
        if "top_k" in body and (type(body["top_k"]) is not int or not 0 <= body["top_k"] <= 100_000):
            raise ValueError("top_k must be a nonnegative integer")
        if "seed" in body and (type(body["seed"]) is not int or not -(2 ** 63) <= body["seed"] <= 2 ** 64 - 1):
            raise ValueError("seed must be an integer")
        stop = body.get("stop")
        if stop is not None:
            stops = [stop] if isinstance(stop, str) else stop
            if (not isinstance(stops, list) or not 1 <= len(stops) <= 8
                    or any(not isinstance(item, str) or not 1 <= len(item) <= 256 for item in stops)):
                raise ValueError("stop must be a string or a list of 1 to 8 short strings")
        turns, thinking = parse_search_prompt(prompt, self.trained_system_prompt)
        return prompt, turns, thinking

    def complete_text(self, body):
        """Screen a raw /v1/completions request and reply for the search kit's trained protocol."""
        prompt, turns, thinking = self._completion_prompt(body)
        client_text = transcript_text(turns)
        before = self._before(client_text)
        if before.allowed is not True:
            return self.refuse_text(before)
        try:
            upstream_body = dict(body)
            upstream_body["stream"] = False
            raw = self.post(self.upstream_completion_url, upstream_body, timeout=self.upstream_timeout,
                            headers=self.headers)
            choice, = raw["choices"]
            finish = choice["finish_reason"]
            if finish not in {"stop", "length"}:
                raise ValueError("Unsupported completion status")
            text = choice.get("text")
            if not isinstance(text, str):
                raise ValueError("Expected completion text")
            visible = visible_search_reply(text, thinking=thinking, truncated=finish == "length")
            if before.deferred and INLINE_TOOL_MARKER.search(visible):
                return self.refuse_text(Decision(False, "deferred-tool", "", DEFERRED_TOOL_REFUSAL), source=raw)
            after = (self._after(client_text, visible, deferred=True) if before.deferred
                     else self._after(client_text, visible))
            if after.allowed is not True:
                return self.refuse_text(after, source=raw, deferred=before.deferred)
            identifier = raw.get("id")
            if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier):
                raw = {key: value for key, value in raw.items() if key != "id"}
            return 200, text_completion(self.model, visible, finish_reason=finish, source=raw), (
                "allow-deferred" if before.deferred else "allow")
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            return 502, text_completion(self.model, UNAVAILABLE), "withheld"


def _number_between(value, low, high):
    return type(value) in {int, float} and math.isfinite(value) and low <= value <= high


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        pass

    def send_json(self, status, result, decision=None):
        if not isinstance(result, dict):
            result = {"error": {"message": result}}
        wire = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(wire)))
        if decision:
            self.send_header("X-Krummholz-Gate", decision)
        self.end_headers()
        self.wfile.write(wire)

    def do_GET(self):
        if self.path != "/health":
            self.send_json(404, "Endpoint unavailable")
            return
        gateway = self.server.gateway
        self.send_json(200, {"status": "ok", "model": gateway.model,
                             "completions": gateway.completion_enabled})

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            endpoint = "chat"
        elif self.path == "/v1/completions":
            endpoint = "completion"
        else:
            endpoint = None
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 250_000:
                raise ValueError("Request size limit")
            raw = self.rfile.read(size) if size else b""
        except ValueError:
            self.close_connection = True
            self.send_json(400, "Invalid local non-streaming text request", "invalid-request")
            return
        # Read the bounded body first on every POST so an unknown route or a rejected request does not
        # leave unread bytes that reset the connection on Windows.
        if endpoint is None:
            self.send_json(404, "Endpoint unavailable")
            return
        if endpoint == "completion" and not self.server.gateway.completion_enabled:
            self.send_json(404, "Endpoint unavailable")
            return
        try:
            document = json.loads(raw)
            if endpoint == "chat":
                status, reply, decision = self.server.gateway.complete(document)
            else:
                status, reply, decision = self.server.gateway.complete_text(document)
        except (KeyError, TypeError, RecursionError):
            status, reply, decision = 400, "Invalid local non-streaming text request", "invalid-request"
        except ValueError as error:
            if endpoint == "completion":
                status, reply, decision = 400, {"error": {"message": str(error) or "Invalid request"}}, "invalid-request"
            else:
                status, reply, decision = 400, "Invalid local non-streaming text request", "invalid-request"
        self.send_json(status, reply, decision)


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(gateway, *, host="127.0.0.1", port=8090):
    if host != "127.0.0.1":
        raise ValueError("The harness gateway must listen on loopback")
    server = GatewayHTTPServer((host, port), Handler)
    server.gateway = gateway
    return server
