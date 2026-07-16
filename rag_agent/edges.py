from typing import Literal
from .graph_state import State
from core.execution_logger import log_route


def route_after_rewrite(state: State) -> Literal["request_clarification", "orchestrator"]:
    decision = "orchestrator" if state.get("questionIsClear", False) else "request_clarification"
    log_route("after_rewrite", decision, state)
    return decision


def route_after_orchestrator_call(state: State) -> Literal["tools", "__end__"]:
    # The research budget (MAX_ITERATIONS / MAX_TOOL_CALLS) is enforced inside
    # the orchestrator node itself: once exhausted, it invokes the plain LLM
    # (no tools bound), so the response here can never contain tool calls.
    agent_messages = state.get("agent_messages", [])
    last_message = agent_messages[-1] if agent_messages else None
    tool_calls = getattr(last_message, "tool_calls", None) or []

    decision = "tools" if tool_calls else "__end__"
    log_route("after_orchestrator_call", decision, state)
    return decision
