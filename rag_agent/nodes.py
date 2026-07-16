from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, AIMessage, ToolMessage

from .graph_state import State
from .schemas import QueryAnalysis
from .prompts import (
    get_conversation_summary_prompt,
    get_rewrite_query_prompt,
    get_orchestrator_prompt,
)
import config

if config.MAIN_HISTORY_MESSAGES_TO_KEEP < 2:
    raise ValueError("MAIN_HISTORY_MESSAGES_TO_KEEP must be at least 2.")

PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP = max(config.MAIN_HISTORY_MESSAGES_TO_KEEP - 1, 0)


def _is_plain_conversation_message(msg) -> bool:
    return (
        isinstance(msg, (HumanMessage, AIMessage))
        and not getattr(msg, "tool_calls", None)
        and not getattr(msg, "name", None)
    )


def _name_internal_message(message, name):
    """Tag a message so it is not treated as plain chat history."""
    return message.model_copy(update={"name": name})


def _retrieval_contexts(messages) -> list[str]:
    contexts = []
    ignored_prefixes = ("NO_RELEVANT_CHUNKS", "RETRIEVAL_ERROR:")
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = str(message.content).strip()
        if content and not content.startswith(ignored_prefixes):
            parts = content.split(config.CHUNK_SEPARATOR)
            contexts.extend(part for part in parts if part)
    return list(dict.fromkeys(contexts))


def _format_conversation(messages) -> str:
    lines = []
    for msg in messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _remove_messages_not_in(messages, keep_ids):
    removals = []
    for msg in messages:
        msg_id = getattr(msg, "id", None)
        if isinstance(msg, SystemMessage) or not msg_id:
            continue
        if msg_id not in keep_ids:
            removals.append(RemoveMessage(id=msg_id))
    return removals


def _clear_messages(messages):
    return [RemoveMessage(id=msg.id) for msg in messages if getattr(msg, "id", None)]


def _recent_conversation(messages, pending_query="") -> list:
    """Return recent context before the current user message.

    During clarification, exclude the unresolved query and the assistant's
    clarification request because they are represented explicitly.
    """
    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    recent_messages = plain_messages[:-1]

    if pending_query:
        for index in range(len(recent_messages) - 1, -1, -1):
            msg = recent_messages[index]
            if isinstance(msg, HumanMessage) and str(msg.content).strip() == pending_query:
                return recent_messages[:index]

    return recent_messages


def summarize_history(state: State, llm):
    messages = state.get("messages", [])
    # Reset per-turn bookkeeping (loop counters and dedup/citation lists).
    updates = {
        "tool_call_count": 0,
        "iteration_count": 0,
        "retrieval_keys": [],
        "retrieved_contexts": [],
    }

    if not messages:
        return updates

    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    keep_count = PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP
    messages_to_summarize = plain_messages[:-keep_count] if len(plain_messages) > keep_count else []
    keep_ids = {getattr(msg, "id", None) for msg in plain_messages[-keep_count:]}
    keep_ids.discard(None)

    removals = _remove_messages_not_in(messages, keep_ids)
    if removals:
        updates["messages"] = removals

    if not messages_to_summarize:
        return updates

    existing_summary = state.get("conversation_summary", "").strip()
    conversation = "Existing summary:\n"
    conversation += f"{existing_summary or '(none)'}\n\n"
    conversation += "New messages to merge into the summary:\n"
    conversation += _format_conversation(messages_to_summarize)

    summary_response = llm.invoke([
        SystemMessage(content=get_conversation_summary_prompt()),
        HumanMessage(content=conversation),
    ])
    updates["conversation_summary"] = summary_response.content.strip()
    return updates


def rewrite_query(state: State, llm):
    last_message = state["messages"][-1]
    current_query = str(last_message.content).strip()
    conversation_summary = state.get("conversation_summary", "").strip()
    pending_query = state.get("pendingQuery", "").strip()
    pending_clarifications = state.get("pendingClarifications", [])
    recent_messages = _recent_conversation(state["messages"], pending_query)

    context_parts = []
    if conversation_summary:
        context_parts.append(f"Conversation Summary:\n{conversation_summary}")
    if recent_messages:
        context_parts.append(f"Recent Conversation:\n{_format_conversation(recent_messages)}")

    if pending_query:
        clarifications = [*pending_clarifications, current_query]
        clarification_text = "\n".join(
            f"{index}. {value}" for index, value in enumerate(clarifications, start=1)
        )
        context_parts.append(
            f"Unresolved User Query:\n{pending_query}\n\n"
            f"User Clarifications:\n{clarification_text}"
        )
        original_query = f"{pending_query}\nClarifications:\n{clarification_text}"
    else:
        clarifications = []
        context_parts.append(f"User Query:\n{current_query}")
        original_query = current_query

    context_section = "\n\n".join(context_parts)
    llm_with_structure = llm.with_structured_output(QueryAnalysis)
    response = llm_with_structure.invoke(
        [SystemMessage(content=get_rewrite_query_prompt()), HumanMessage(content=context_section)]
    )
    clarification_message_update = (
        [_name_internal_message(last_message, "clarification_response")] if pending_query else []
    )

    if response.questions and response.is_clear:
        # Multiple rewritten sub-questions are combined into one retrieval task
        # instead of fanning out to parallel agents — keeps the graph single-loop.
        combined_question = " ".join(q.strip() for q in response.questions if q.strip())
        return {
            "questionIsClear": True,
            "originalQuery": original_query,
            "question": combined_question,
            "pendingQuery": "",
            "pendingClarifications": [],
            "messages": clarification_message_update,
            "agent_messages": _clear_messages(state.get("agent_messages", [])),
        }

    clarification = (
        response.clarification_needed
        if response.clarification_needed and len(response.clarification_needed.strip()) > 10
        else "I need more information to understand your question."
    )
    return {
        "questionIsClear": False,
        "originalQuery": "",
        "pendingQuery": pending_query or current_query,
        "pendingClarifications": clarifications,
        "messages": clarification_message_update + [AIMessage(content=clarification, name="clarification")],
    }


def request_clarification(state: State):
    return {}


def orchestrator(state: State, llm, llm_with_tools):
    sys_msg = SystemMessage(content=get_orchestrator_prompt())
    agent_messages = state.get("agent_messages", [])

    already_used = state.get("retrieval_keys", [])
    reminder = (
        [HumanMessage(content="Already executed searches (do not repeat):\n" + "\n".join(f"- {q}" for q in already_used))]
        if already_used else []
    )

    if not agent_messages:
        human_msg = HumanMessage(content=state["question"], name="agent_question")
        force_search = HumanMessage(content="YOU MUST CALL 'search_chunks' AS THE FIRST STEP TO ANSWER THIS QUESTION.")
        response = llm_with_tools.invoke([sys_msg] + reminder + [human_msg, force_search])
        response = _name_internal_message(response, "agent_response")
        updates = {
            "agent_messages": [human_msg, response],
            "tool_call_count": len(response.tool_calls or []),
            "iteration_count": 1,
        }
        if not response.tool_calls:
            updates["messages"] = [AIMessage(content=response.content)]
        return updates

    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)
    if iteration >= config.MAX_ITERATIONS or tool_count > config.MAX_TOOL_CALLS:
        # Research budget exhausted: invoke the plain LLM (no tools bound) so
        # the response cannot request more searches and must be a final answer.
        finalize = HumanMessage(content=(
            "The research limit has been reached. Provide the final answer now "
            "using only the evidence retrieved above. If the evidence is "
            "incomplete, answer with what is available and mention only the "
            "missing parts that matter to the user query. Do not describe the "
            "retrieval process, limits, or internal reasoning."
        ))
        response = llm.invoke([sys_msg] + reminder + agent_messages + [finalize])
        response = _name_internal_message(response, "agent_response")
        return {
            "agent_messages": [finalize, response],
            "iteration_count": iteration + 1,
            "messages": [AIMessage(content=response.content)],
        }

    response = llm_with_tools.invoke([sys_msg] + reminder + agent_messages)
    response = _name_internal_message(response, "agent_response")
    tool_calls = getattr(response, "tool_calls", None) or []
    updates = {
        "agent_messages": [response],
        "tool_call_count": state.get("tool_call_count", 0) + len(tool_calls),
        "iteration_count": state.get("iteration_count", 0) + 1,
    }
    if not tool_calls:
        updates["messages"] = [AIMessage(content=response.content)]
    return updates


def track_retrieval(state: State):
    """Runs right after the tools node: records which searches were already run
    (so the orchestrator prompt's 'do not repeat' instruction is truthful) and
    accumulates retrieved chunk text for citations / RAGAS evaluation.
    """
    agent_messages = state.get("agent_messages", [])
    new_queries = []
    for msg in reversed(agent_messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                query = tc["args"].get("query", "")
                if query:
                    new_queries.append(query)
            break

    retrieval_keys = list(dict.fromkeys(state.get("retrieval_keys", []) + new_queries))
    retrieved_contexts = list(dict.fromkeys(state.get("retrieved_contexts", []) + _retrieval_contexts(agent_messages)))
    return {"retrieval_keys": retrieval_keys, "retrieved_contexts": retrieved_contexts}
