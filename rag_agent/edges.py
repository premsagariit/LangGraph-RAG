from typing import Literal
from .graph_state import State
from config import MAX_ITERATIONS, MAX_TOOL_CALLS
from core.execution_logger import log_route


def route_after_rewrite(state: State) -> Literal["request_clarification", "orchestrator"]:
    decision = "orchestrator" if state.get("questionIsClear", False) else "request_clarification"
    log_route("after_rewrite", decision, state)
    return decision


def route_after_orchestrator_call(state: State) -> Literal["tools", "fallback_response", "__end__"]:
    agent_messages = state.get("agent_messages", [])
    last_message = agent_messages[-1] if agent_messages else None
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        decision = "__end__"
        log_route("after_orchestrator_call", decision, state)
        return decision

    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)

    # The counters already include the current LLM response. Allow a final
    # answer at the iteration boundary, but do not execute tool calls that
    # would exceed the configured research budget.
    if iteration >= MAX_ITERATIONS or tool_count > MAX_TOOL_CALLS:
        decision = "fallback_response"
    else:
        decision = "tools"

    log_route("after_orchestrator_call", decision, state)
    return decision
