from functools import partial

from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode

from .graph_state import State
from core.execution_logger import logged_node
from .nodes import (
    fallback_response,
    orchestrator,
    request_clarification,
    rewrite_query,
    summarize_history,
    track_retrieval,
)
from .edges import route_after_orchestrator_call, route_after_rewrite


def create_agent_graph(llm, tools_list):
    llm_with_tools = llm.bind_tools(tools_list)
    tool_node = ToolNode(tools_list, messages_key="agent_messages")

    checkpointer = InMemorySaver()

    print("Compiling agent graph...")
    builder = StateGraph(State)
    builder.add_node("summarize_history", logged_node("summarize_history", partial(summarize_history, llm=llm)))
    builder.add_node("rewrite_query", logged_node("rewrite_query", partial(rewrite_query, llm=llm)))
    builder.add_node("request_clarification", logged_node("request_clarification", request_clarification))
    builder.add_node("orchestrator", logged_node("orchestrator", partial(orchestrator, llm_with_tools=llm_with_tools)))
    builder.add_node("tools", tool_node)
    builder.add_node("track_retrieval", logged_node("track_retrieval", track_retrieval))
    builder.add_node("fallback_response", logged_node("fallback_response", partial(fallback_response, llm=llm)))

    builder.add_edge(START, "summarize_history")
    builder.add_edge("summarize_history", "rewrite_query")
    builder.add_conditional_edges(
        "rewrite_query", route_after_rewrite,
        {"request_clarification": "request_clarification", "orchestrator": "orchestrator"},
    )
    builder.add_edge("request_clarification", "rewrite_query")
    builder.add_conditional_edges(
        "orchestrator", route_after_orchestrator_call,
        {"tools": "tools", "fallback_response": "fallback_response", "__end__": END},
    )
    builder.add_edge("tools", "track_retrieval")
    builder.add_edge("track_retrieval", "orchestrator")
    builder.add_edge("fallback_response", END)

    agent_graph = builder.compile(checkpointer=checkpointer, interrupt_before=["request_clarification"])

    print("Agent graph compiled successfully.")
    return agent_graph
