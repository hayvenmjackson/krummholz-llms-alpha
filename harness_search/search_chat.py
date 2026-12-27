"""Run the released search kit's chat loop against the harness gateway.

The search kit is loaded from its installed directory; nothing in the kit is modified or vendored. The
kit's Engine still renders the trained prompt and calls /v1/completions on the harness gateway, so every
model call and reply is screened. This wrapper only turns a gateway refusal or outage (HTTP 400/502/503)
into a clear, fail-closed message instead of an uncaught urllib traceback.
"""

import json
from pathlib import Path
import sys
import urllib.error


class HarnessWithheld(RuntimeError):
    """The harness refused the request, the reply or the judge, so no answer may be shown."""


class SearchKitUnavailable(RuntimeError):
    """The installed search kit could not be loaded."""


def _detail(error):
    try:
        raw = error.read(64_000)
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return "the gateway returned an unreadable error"
    if isinstance(payload, dict):
        message = payload.get("error")
        if isinstance(message, dict) and isinstance(message.get("message"), str):
            return message["message"]
        if isinstance(message, str):
            return message
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            text = choices[0].get("text")
            if isinstance(text, str) and text:
                return text
    return "the gateway returned an invalid response"


def load_kit(search_kit):
    """Import krummholz_search.chat from the given installed kit directory."""
    search_kit = Path(search_kit).resolve()
    if not (search_kit / "krummholz_search" / "chat.py").is_file():
        raise SearchKitUnavailable(f"No search kit found at {search_kit} (expected krummholz_search/chat.py).")
    if str(search_kit) not in sys.path:
        sys.path.insert(0, str(search_kit))
    try:
        import krummholz_search.chat as chat
    except ImportError as error:
        raise SearchKitUnavailable(f"The search kit could not be imported: {error}. Install its dependency: "
                                   "python -m pip install jinja2") from None
    if Path(chat.__file__).resolve().parent.parent != search_kit:
        raise SearchKitUnavailable(f"krummholz_search was already imported from {chat.__file__}, not {search_kit}.")
    return chat


def run(search_kit, argv):
    """Run the kit's CLI with fail-closed gateway error handling. Returns a process exit code."""
    chat = load_kit(search_kit)
    clean = lambda value: chat.UNPRINTABLE.sub("", str(value))
    original = chat.Engine

    class GuardedEngine(original):
        def complete(self, messages, think):
            try:
                return super().complete(messages, think)
            except urllib.error.HTTPError as error:
                detail = clean(_detail(error)) or "the harness refused the model call"
                if error.code == 503:
                    raise HarnessWithheld(f"The harness withheld the reply: {detail}") from None
                raise HarnessWithheld(f"The harness gateway rejected the model call (HTTP {error.code}): {detail}") from None
            except urllib.error.URLError as error:
                raise HarnessWithheld(f"Could not reach the harness gateway at {self.url}: {error.reason}") from None
            except TimeoutError:
                raise HarnessWithheld("The harness gateway timed out waiting for the model.") from None
            except OSError as error:
                raise HarnessWithheld(f"Lost the connection to the harness gateway at {self.url}: {error}") from None

    chat.Engine = GuardedEngine
    try:
        chat.main(argv)
        return 0
    except HarnessWithheld as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    finally:
        chat.Engine = original
