from typing import Annotated, List
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages


class State(MessagesState):
    """State for the RAG agent graph.

    `messages` holds the visible conversation (user turns, clarifications,
    final answers) — this is what gets summarized/trimmed and shown in the UI.

    `agent_messages` is a separate scratchpad for the tool-calling loop
    (forced search instruction, tool calls, tool outputs). It uses the same
    add_messages reducer as `messages` so the orchestrator/tools nodes can
    append to it turn by turn, and it's cleared (via RemoveMessage) at the
    start of every new user turn in `rewrite_query`.

    Everything else is a plain field: nodes compute the new value themselves
    and return it whole, so a fresh turn can reset counters/lists just by
    overwriting them in `summarize_history`.
    """
    agent_messages: Annotated[List, add_messages] = []
    questionIsClear: bool = False
    conversation_summary: str = ""
    originalQuery: str = ""
    pendingQuery: str = ""
    pendingClarifications: List[str] = []
    question: str = ""
    retrieval_keys: List[str] = []
    retrieved_contexts: List[str] = []
    tool_call_count: int = 0
    iteration_count: int = 0
