"""Custom exceptions. Raising one of these stops the agent loop."""


class LoopShieldError(Exception):
    """Base class for every LoopShield stop signal."""

    reason = "STOPPED"


class LoopDetectedError(LoopShieldError):
    """The agent is repeating itself without making progress."""

    reason = "LOOP_DETECTED"


class BudgetExceededError(LoopShieldError):
    """A step, API call, token, cost or time limit was reached."""

    reason = "BUDGET_EXCEEDED"
