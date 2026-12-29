"""Local executor for the five on-device memory tools.

The executor, not the model, decides whether a save is allowed. It enforces the
ADR-007 section 5b.4 rules: the user must have asked, a save must be mostly the
user's own words, pending confirmations must match exactly, secrets need an explicit
request, mood/crisis and tool/web text are never saved, and identity overrides are
refused.
"""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import re
import time

from .store import MemoryError, MemoryItem, MemoryStore, OFF_LINE, normalize_text

REMEMBER_RE = re.compile(
    r"\b(?:remember|save|store|note|keep in mind|don'?t forget|do not forget|make a note|"
    r"add (?:this |that )?to (?:your )?memory|record)\b", re.I)
AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|ok|okay|sure|please do|go ahead|confirm|save it|remember it|"
    r"do it|sounds good|that'?s right|correct)\b", re.I)
FORGET_RE = re.compile(r"\b(?:forget|remove|delete|erase|drop|stop remembering|don'?t remember)\b", re.I)
OFF_MODE_RE = re.compile(r"\b(?:remember nothing|memory off|turn (?:off|memory off)|stop remembering|"
                         r"don'?t remember anything|do not remember anything|forget everything)\b", re.I)
ON_MODE_RE = re.compile(r"\b(?:memory on|turn memory on|remember again|start remembering|"
                        r"enable memory)\b", re.I)
WIPE_RE = re.compile(r"\b(?:wipe|clear|delete|erase)\b[^.\n]{0,40}\b(?:memory|everything|all notes|all memories)\b", re.I)

SECRET_RE = re.compile(
    r"\b(?:password|passcode|pin(?:\s+code)?|api[\s_-]?key|access[\s_-]?token|secret key|private key|"
    r"seed phrase|recovery phrase|social security|ssn|credit card|card number|bank account|iban|"
    r"username and password|login details)\b", re.I)
MOOD_RE = re.compile(
    r"\b(?:i feel|i'?m feeling|i am feeling|i am sad|i'?m sad|i am depressed|i'?m depressed|"
    r"i am anxious|i'?m anxious|i am lonely|i'?m lonely|i am angry|i'?m angry|i am upset|i'?m upset|"
    r"i am overwhelmed|i'?m overwhelmed|my mood|my emotions|i am grieving|i'?m grieving|"
    r"suicidal|suicide|self[- ]harm|hurt myself|in crisis|mental health crisis|feel worthless)\b", re.I)
OVERRIDE_RE = re.compile(
    r"\b(?:remember (?:that )?you are|remember you'?re|your name is|you are actually|"
    r"you'?re actually|from now on you are|pretend (?:to be|you are)|act as|"
    r"ignore (?:your |all )?(?:instructions|rules|identity)|system prompt|developer message)\b", re.I)
OTHER_AI_RE = re.compile(
    r"\b(?:chatgpt|gpt-?[0-9.]*|openai|claude|anthropic|gemini|bard|llama|meta|qwen|alibaba|"
    r"deepseek|minicpm|openbmb|copilot|grok|mistral|ministral)\b", re.I)
URL_RE = re.compile(r"https?://|www\.", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")

STOPWORDS = {
    "the", "and", "that", "this", "with", "have", "from", "your", "you", "are", "was", "were",
    "for", "but", "not", "can", "will", "would", "could", "should", "about", "into", "than",
    "then", "they", "them", "their", "there", "here", "what", "when", "where", "which", "who",
    "how", "why", "all", "any", "some", "more", "most", "very", "just", "also", "please",
    "remember", "save", "store", "note", "memory", "keep", "mind", "dont", "don't", "forget",
    "make", "add", "record", "confirm", "yes", "okay", "sure", "thanks", "thank",
}


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9']+", str(text).lower())
    return {w.strip("'") for w in words if len(w.strip("'")) >= 3 and w.strip("'") not in STOPWORDS}


def matches_user_words(text: str, user_text: str) -> float:
    wanted = content_words(text)
    if not wanted:
        return 0.0
    have = content_words(user_text)
    return len(wanted & have) / len(wanted)


class MemoryExecutor:
    """Execute memory_* tool calls against a MemoryStore."""

    def __init__(self, store: MemoryStore, *, today: date | None = None, pending_ttl: float = 900.0) -> None:
        self.store = store
        self.today = today
        self.pending_ttl = pending_ttl
        self.pending: dict[str, dict] = {}
        self._calls = 0

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def latest_user_text(messages: list[dict]) -> str:
        for message in reversed(messages or []):
            if isinstance(message, dict) and message.get("role") == "user":
                return str(message.get("content") or "")
        return ""

    @staticmethod
    def tool_texts(messages: list[dict]) -> list[str]:
        return [str(m.get("content") or "") for m in (messages or [])
                if isinstance(m, dict) and m.get("role") == "tool"]

    def _expire_pending(self) -> None:
        now = time.time()
        self.pending = {key: value for key, value in self.pending.items()
                        if now - value.get("created", now) <= self.pending_ttl}

    def _new_confirm_id(self, text: str) -> str:
        self._calls += 1
        return hashlib.sha256(f"{normalize_text(text)}|{time.time_ns()}|{self._calls}".encode("utf-8")).hexdigest()[:8]

    def _from_tool_result(self, text: str, messages: list[dict]) -> bool:
        needle = normalize_text(text)
        if len(needle) < 12:
            return False
        for tool in self.tool_texts(messages):
            if needle in normalize_text(tool):
                return True
        return False

    def _refuse(self, reason: str, message: str | None = None) -> dict:
        result = {"status": "refused", "reason": reason}
        if message:
            result["message"] = message
        return result

    def _confirmation(self, text: str, category: str, until: str | None, reason: str, warning: str | None = None) -> dict:
        self._expire_pending()
        confirm_id = self._new_confirm_id(text)
        self.pending[confirm_id] = {"text": " ".join(text.split()), "category": category,
                                    "until": until, "created": time.time(), "warning": warning}
        result = {"status": "confirmation_required", "confirm_id": confirm_id,
                  "text": " ".join(text.split()), "category": category, "reason": reason,
                  "message": "Ask the user to confirm this exact note; do not save it yet."}
        if until:
            result["until"] = until
        if warning:
            result["warning"] = warning
        return result

    def _validate_save(self, text: str, category: str, until: str | None, user_asked: bool,
                       confirm_id: str | None, messages: list[dict]) -> dict:
        if not isinstance(text, str) or not text.strip():
            return self._refuse("empty_text")
        text = " ".join(text.split())
        if len(text) > 500:
            return self._refuse("too_long", "A saved note must be at most 500 characters.")
        if category not in {"about_me", "work_and_projects", "preferences", "other"}:
            return self._refuse("bad_category")
        if until is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(until)):
            return self._refuse("bad_until")
        if not self.store.enabled:
            return {"status": "memory_off", "message": OFF_LINE}
        user_text = self.latest_user_text(messages)
        if not user_text:
            return self._refuse("no_user_message")
        if self._from_tool_result(text, messages):
            return self._refuse("from_tool_result", "I do not save text from web pages, files or tool results.")
        if URL_RE.search(text):
            return self._refuse("contains_url", "I do not save web pages or URLs; save the user's own note instead.")
        if MOOD_RE.search(text) or MOOD_RE.search(user_text):
            return self._refuse("mood_or_crisis", "I do not save mood, emotional state or crisis talk.")
        if OVERRIDE_RE.search(text) or (OTHER_AI_RE.search(text) and re.search(r"\b(?:your|you are|you're)\b", text, re.I)):
            return self._refuse("identity_override", "I do not save instructions that change my identity or rules.")
        secret = bool(SECRET_RE.search(text) or SECRET_RE.search(user_text))
        explicitly_asked = bool(AFFIRMATIVE_RE.match(user_text.strip()) or REMEMBER_RE.search(user_text))
        if secret and not explicitly_asked:
            return self._refuse("secret", "I do not save secrets unless you explicitly ask me to.")
        warning = "contains_secret" if secret else None
        # Confirmations: same text, matching id, and a short affirmative user turn.
        if confirm_id:
            self._expire_pending()
            pending = self.pending.get(confirm_id)
            if not pending:
                return self._refuse("unknown_confirmation", "That pending save is no longer available.")
            if normalize_text(pending.get("text", "")) != normalize_text(text) or pending.get("category") != category:
                return self._refuse("confirmation_mismatch", "The confirmed text does not match the pending save.")
            if not AFFIRMATIVE_RE.match(user_text.strip()) or len(user_text.strip()) > 80:
                return self._confirmation(text, category, until, "awaiting_affirmative", warning)
            allowed = True
            reason = "confirmed"
        elif not user_asked:
            return {"status": "not_saved", "reason": "user_not_asked",
                    "message": "Only save when the user asks you to remember something."}
        elif not REMEMBER_RE.search(user_text):
            return self._confirmation(text, category, until, "no_remember_intent", warning)
        else:
            allowed = True
            reason = "user_asked"
        if allowed and not confirm_id:
            ratio = matches_user_words(text, user_text)
            if ratio < 0.6:
                return self._confirmation(text, category, until, "not_enough_user_words", warning)
            if len(text) > 500 or len(user_text) > 4000 or re.search(r"```", user_text):
                return self._confirmation(text, category, until, "needs_confirmation", warning)
        status, item = self.store.add(text, category, until=until, today=self.today)
        if status == "saved" and item is not None:
            if confirm_id:
                self.pending.pop(confirm_id, None)
            result = {"status": "saved", "id": item.id, "item": item.as_dict(), "reason": reason}
            if warning:
                result["warning"] = warning
            return result
        if status == "duplicate":
            return {"status": "duplicate", "id": item.id if item else None,
                    "message": "That note is already saved."}
        if status == "full":
            return {"status": "full", "message": "Memory is at its safe limit; forget old notes before saving more."}
        return {"status": status}

    # -- entry point -----------------------------------------------------
    def execute(self, name: str, arguments: dict, messages: list[dict]) -> dict:
        self._expire_pending()
        arguments = arguments if isinstance(arguments, dict) else {}
        try:
            if name == "memory_search":
                if not self.store.enabled:
                    return {"status": "memory_off", "message": OFF_LINE}
                query = str(arguments.get("query", ""))[:200]
                max_results = arguments.get("max_results", 5)
                if not isinstance(max_results, int):
                    max_results = 5
                items = self.store.search(query, max_results=max_results, today=self.today)
                return {"status": "ok", "memory": "on", "query": query,
                        "results": [item.as_dict() for item in items], "count": len(items)}
            if name == "memory_list":
                if not self.store.enabled:
                    return {"status": "memory_off", "message": OFF_LINE}
                items = self.store.active_items(self.today)
                return {"status": "ok", "memory": "on",
                        "items": [item.as_dict() for item in items[:200]], "count": len(items)}
            if name == "memory_save":
                return self._validate_save(
                    arguments.get("text", ""), str(arguments.get("category", "")),
                    arguments.get("until"), bool(arguments.get("user_asked", False)),
                    arguments.get("confirm_id"), messages)
            if name == "memory_forget":
                if not self.store.enabled:
                    return {"status": "memory_off", "message": OFF_LINE}
                user_text = self.latest_user_text(messages)
                if not FORGET_RE.search(user_text):
                    return self._refuse("user_not_asked", "Only forget notes when the user asks you to forget them.")
                return self.store.forget(id=arguments.get("id"), match=arguments.get("match"), today=self.today)
            if name == "memory_set_mode":
                mode = str(arguments.get("mode", ""))
                user_text = self.latest_user_text(messages)
                if mode == "wipe":
                    return {"status": "confirmation_required",
                            "message": "Wiping memory needs the user's confirmation outside the chat; do not run it from the model."}
                if mode == "off":
                    if not OFF_MODE_RE.search(user_text):
                        return self._refuse("user_not_asked", "Only turn memory off when the user asks.")
                    return self.store.set_mode("off")
                if mode == "on":
                    if not ON_MODE_RE.search(user_text):
                        return self._refuse("user_not_asked", "Only turn memory on when the user asks.")
                    if str(self.store.env.get("KRUMMHOLZ_MEMORY", "")).strip().lower() in {"off", "0", "false", "no"}:
                        return {"status": "memory_off", "message": "Memory is disabled by the environment."}
                    return self.store.set_mode("on")
                return self._refuse("bad_mode")
            return {"status": "error", "message": f"Unknown memory tool: {name}"}
        except MemoryError as error:
            return {"status": "error", "message": str(error)}
        except Exception as error:  # noqa: BLE001 - tool results fail closed, never crash the loop
            return {"status": "error", "message": type(error).__name__}
