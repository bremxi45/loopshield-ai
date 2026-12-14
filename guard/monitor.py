"""The LoopShield guard: counts usage, detects loops, stops the agent."""
import json
import time
from dataclasses import dataclass

from guard.exceptions import (
    BudgetExceededError,
    LoopDetectedError,
    LoopShieldError,
)


@dataclass
class GuardConfig:
    max_steps: int = 15
    max_api_calls: int = 25          # model calls + tool calls
    max_tokens: int = 6000
    max_cost_usd: float = 0.05
    max_seconds: float = 120.0
    repeat_threshold: int = 3        # A -> A -> A
    cycle_repeats: int = 2           # A -> B -> A -> B
    max_cycle_length: int = 3        # also catches A -> B -> C -> A -> B -> C
    price_in_per_1k: float = 0.001   # illustrative price, not a real quote
    price_out_per_1k: float = 0.002  # illustrative price, not a real quote
    projected_steps: int = 50        # assumed length of an unguarded runaway


def find_loop(history, repeat_threshold, cycle_repeats, max_cycle_length):
    """Return a description of a loop at the end of history, or None."""
    # 1) The same action again and again.
    tail = history[-repeat_threshold:]
    if len(tail) == repeat_threshold and len(set(tail)) == 1:
        return f"same action repeated {repeat_threshold} times in a row"

    # 2) A short cycle of different actions that keeps coming back.
    for length in range(2, max_cycle_length + 1):
        size = length * cycle_repeats
        tail = history[-size:]
        if len(tail) < size:
            continue
        block = tail[:length]
        if len(set(block)) > 1 and tail == block * cycle_repeats:
            return (f"cycle of {length} actions repeated "
                    f"{cycle_repeats} times")
    return None


def describe_action(action):
    """Short human-readable text for a model action, used in the trace."""
    if not isinstance(action, dict):
        return str(action)[:90]
    if "final" in action:
        return "final answer"
    args = ", ".join(f"{k}={v!r}" for k, v in action.get("args", {}).items())
    return f"{action.get('tool')}({args})"[:90]


class LoopShield:
    """Wraps an agent run. The agent must call tools and models through it."""

    def __init__(self, config=None, on_event=None, clock=time.monotonic):
        self.config = config or GuardConfig()
        self.on_event = on_event
        self.clock = clock
        self.started = clock()
        self.steps = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.history = []
        self.events = []
        self.usage_log = []  # tokens and cost after every model call
        self.error = None

    # ---------- measurements ----------
    @property
    def api_calls(self):
        return self.llm_calls + self.tool_calls

    @property
    def tokens(self):
        return self.tokens_in + self.tokens_out

    def price(self, tokens_in, tokens_out):
        return (tokens_in * self.config.price_in_per_1k
                + tokens_out * self.config.price_out_per_1k) / 1000

    @property
    def cost(self):
        return self.price(self.tokens_in, self.tokens_out)

    def estimated_saving(self):
        """Average cost per step so far, projected over the steps avoided."""
        if self.error is None or self.steps == 0:
            return 0.0
        remaining = max(0, self.config.projected_steps - self.steps)
        return self.cost / self.steps * remaining

    # ---------- logging and stopping ----------
    def record(self, event_type, detail):
        event = {"step": self.steps, "type": event_type, "detail": detail}
        self.events.append(event)
        if self.on_event:
            self.on_event(event)

    def stop(self, error_class, message):
        self.error = error_class(message)
        self.record("ALERT", f"{self.error.reason}: {message}")
        raise self.error

    def check_alive(self):
        if self.error:  # once tripped, the shield stays tripped
            raise self.error
        if self.clock() - self.started > self.config.max_seconds:
            self.stop(BudgetExceededError,
                      f"time limit of {self.config.max_seconds}s reached")

    def check_api_budget(self):
        if self.api_calls >= self.config.max_api_calls:
            self.stop(BudgetExceededError,
                      f"API call limit ({self.config.max_api_calls}) reached")

    # ---------- checkpoints used by the agent ----------
    def start_step(self):
        self.check_alive()
        if self.steps >= self.config.max_steps:
            self.stop(BudgetExceededError,
                      f"step limit ({self.config.max_steps}) reached")
        self.steps += 1

    def call_llm(self, llm, messages):
        self.check_alive()
        self.check_api_budget()
        # Pre-flight: do not send a prompt that would break the budget.
        estimate = llm.count_tokens(messages)
        if self.tokens + estimate > self.config.max_tokens:
            self.stop(BudgetExceededError,
                      f"next prompt (~{estimate} tokens) would pass the "
                      f"token budget ({self.config.max_tokens})")
        if self.cost + self.price(estimate, 0) > self.config.max_cost_usd:
            self.stop(BudgetExceededError,
                      "next prompt would pass the cost budget "
                      f"(${self.config.max_cost_usd})")
        self.llm_calls += 1
        reply = llm.complete(messages)
        self.tokens_in += reply.tokens_in
        self.tokens_out += reply.tokens_out
        self.usage_log.append({"step": self.steps, "tokens": self.tokens,
                               "cost": round(self.cost, 6)})
        self.record("MODEL", f"{reply.tokens_in} tokens in, "
                             f"{reply.tokens_out} out -> "
                             f"{describe_action(reply.action)}")
        if self.tokens > self.config.max_tokens:
            self.stop(BudgetExceededError,
                      f"token budget ({self.config.max_tokens}) exceeded")
        if self.cost > self.config.max_cost_usd:
            self.stop(BudgetExceededError,
                      f"cost budget (${self.config.max_cost_usd}) exceeded")
        return reply

    def call_tool(self, name, func, args):
        self.check_alive()
        self.check_api_budget()
        self.tool_calls += 1
        try:
            result = str(func(**args))
        except Exception as exc:  # a broken tool must not crash the app
            result = f"ERROR: {exc}"
        self.record("TOOL", f"{name}({args}) -> {result[:80]}")

        # Same tool + same input + same output means no progress was made.
        fingerprint = json.dumps([name, args, result], sort_keys=True)
        self.history.append(fingerprint)
        loop = find_loop(self.history, self.config.repeat_threshold,
                         self.config.cycle_repeats,
                         self.config.max_cycle_length)
        if loop:
            self.stop(LoopDetectedError, loop)
        return result

    def snapshot(self):
        return {
            "steps": self.steps,
            "api_calls": self.api_calls,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tokens": self.tokens,
            "cost": round(self.cost, 6),
            "cost_saved": round(self.estimated_saving(), 6),
        }


__all__ = ["GuardConfig", "LoopShield", "LoopShieldError", "find_loop"]
