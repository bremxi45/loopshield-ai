"""Two interchangeable models: a free mock and an optional real API."""
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

# Free providers that offer an OpenAI-compatible endpoint. Model names change
# often, so the dashboard lets you edit them.
PROVIDERS = {
    "Groq (free key)": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "hint": "Create a free key at console.groq.com.",
    },
    "Google Gemini (free key)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "",
        "hint": "Create a free key in Google AI Studio, then copy a current "
                "model ID from its model list.",
    },
    "Other OpenAI-compatible": {
        "base_url": "",
        "model": "",
        "hint": "Any provider with an OpenAI-style /chat/completions endpoint.",
    },
}

HTTP_HINTS = {
    401: "the API key was rejected",
    403: "the request was refused; check the key and the model access",
    404: "model name or base URL not found",
    429: "free-tier rate limit reached; wait a minute and try again",
}


@dataclass
class Reply:
    action: dict     # {"tool": ..., "args": {...}} or {"final": "..."}
    tokens_in: int
    tokens_out: int


class LLMError(Exception):
    """The real model could not be reached or gave an unusable answer."""


def estimate_tokens(text):
    return max(1, len(text) // 4)  # rough rule: 4 characters per token


class MockLLM:
    """Follows a scripted policy, so every test run gives the same result."""

    def __init__(self, policy):
        self.policy = policy
        self.turn = 0

    def count_tokens(self, messages):
        return estimate_tokens("".join(m["content"] for m in messages))

    def complete(self, messages):
        action = self.policy(self.turn)
        self.turn += 1
        return Reply(action, self.count_tokens(messages),
                     estimate_tokens(json.dumps(action)))


_NAME_PREFIX = re.compile(
    r"^(?:tools?|functions?|default_api|assistant)[.:/]\s*", re.I)


def _clean_name(name):
    """read_file, tool.read_file, functions:read_file -> read_file"""
    name = name.strip()
    while _NAME_PREFIX.match(name):
        name = _NAME_PREFIX.sub("", name, count=1)
    return name


def _as_action(obj):
    """Turn a decoded JSON object into {"tool","args"} or {"final"}, or None.

    Some models ignore the plain-JSON instruction and use their own
    function-call shape, such as {"name": "read_file", "arguments": {...}}.
    That shape is converted here.
    """
    if not isinstance(obj, dict):
        return None
    if "final" in obj:
        return obj
    tool = obj.get("tool", obj.get("name"))
    args = obj.get("args", obj.get("arguments", obj.get("parameters")))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if isinstance(args, dict):
        # a model sometimes wraps our own format inside its function call
        inner = _as_action(args) if ("tool" in args or "final" in args) \
            else None
        if inner:
            return inner
        if isinstance(tool, str):
            return {"tool": _clean_name(tool), "args": args}
    return None


def parse_action(text):
    """Find the first usable JSON action in the model's answer.

    Markdown fences, polite chatter and extra objects are ignored.
    """
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except ValueError:
            obj = None
        action = _as_action(obj)
        if action:
            return action
        pos = text.find("{", pos + 1)
    raise LLMError(f"model did not return a usable action: {text[:120]!r}")


class RealLLM:
    """Calls any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, api_key, model, base_url, max_output_tokens=None,
                 retries=2, retry_wait=5.0):
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.url = base_url.strip().rstrip("/") + "/chat/completions"
        self.max_output_tokens = max_output_tokens
        self.retries = retries
        self.retry_wait = retry_wait

    def count_tokens(self, messages):
        return estimate_tokens("".join(m["content"] for m in messages))

    @staticmethod
    def _recover_failed_tool_call(code, body):
        """Some providers reject a reply where the model used its native
        function-call format. The rejected text is still in the error, so
        use it instead of failing the whole run."""
        if code != 400:
            return None
        try:
            error = json.loads(body).get("error", {})
            return error.get("failed_generation") or None
        except (ValueError, AttributeError):
            return None

    def _wait_time(self, error):
        try:
            return min(float(error.headers.get("Retry-After")), 20.0)
        except (TypeError, ValueError):
            return self.retry_wait

    def chat(self, messages):
        """Send messages. Returns (text, tokens_in, tokens_out)."""
        body = {"model": self.model, "messages": messages}
        if self.max_output_tokens:
            body["max_tokens"] = self.max_output_tokens
        payload = json.dumps(body).encode()
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json",
                   "User-Agent": "LoopShield-AI/1.0",
                   "Authorization": f"Bearer {self.api_key}"}
        data = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(self.url, data=payload,
                                             headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    data = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < self.retries:
                    time.sleep(self._wait_time(exc))
                    continue
                body = exc.read().decode(errors="replace")
                recovered = self._recover_failed_tool_call(exc.code, body)
                if recovered is not None:
                    data = {"choices": [{"message": {"content": recovered}}]}
                    break
                detail = body[:200]
                hint = HTTP_HINTS.get(exc.code, "unexpected response")
                raise LLMError(
                    f"API returned HTTP {exc.code} ({hint}): {detail}")
            except (OSError, ValueError) as exc:
                raise LLMError(f"API call failed: {exc}")
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError("the API reply had no message text")
        usage = data.get("usage") or {}
        tokens_in = usage.get("prompt_tokens") or self.count_tokens(messages)
        tokens_out = usage.get("completion_tokens") or estimate_tokens(text)
        return text, tokens_in, tokens_out

    def complete(self, messages):
        text, tokens_in, tokens_out = self.chat(messages)
        return Reply(parse_action(text), tokens_in, tokens_out)
