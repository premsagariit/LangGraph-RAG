import shutil
import tempfile
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage


def stream_answer(rag_system, thread_id, user_text):
    """Generator of answer text chunks, suitable for st.write_stream.

    Handles both a fresh question and a reply to a pending HITL clarification
    (the graph is paused with `interrupt_before=["request_clarification"]`;
    if it's paused, this turn's input is treated as the clarification answer
    instead of a new question).
    """
    cfg = rag_system.get_config(thread_id)
    current_state = rag_system.agent_graph.get_state(cfg)

    if current_state.next:
        rag_system.agent_graph.update_state(cfg, {"messages": [HumanMessage(content=user_text)]})
        stream_input = None
    else:
        stream_input = {"messages": [HumanMessage(content=user_text)]}

    streamed_any = False
    for chunk, metadata in rag_system.agent_graph.stream(stream_input, config=cfg, stream_mode="messages"):
        node = metadata.get("langgraph_node", "")
        if node in ("orchestrator", "fallback_response") and getattr(chunk, "content", None):
            streamed_any = True
            yield chunk.content

    final_state = rag_system.agent_graph.get_state(cfg)
    if final_state.next:
        # Paused for clarification: nothing streamed above, surface the question.
        yield final_state.values["messages"][-1].content
    elif not streamed_any:
        last_msg = final_state.values["messages"][-1]
        yield getattr(last_msg, "content", "") or "I couldn't generate an answer."


def render_sidebar(doc_manager):
    st.sidebar.header("Documents")

    uploaded = st.sidebar.file_uploader(
        "Upload PDF or Markdown files", type=["pdf", "md"], accept_multiple_files=True
    )
    if st.sidebar.button("Add Documents", disabled=not uploaded, use_container_width=True):
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            saved_paths = []
            for f in uploaded:
                path = tmp_dir / f.name
                path.write_bytes(f.getbuffer())
                saved_paths.append(str(path))

            with st.spinner("Chunking and indexing..."):
                added, skipped = doc_manager.add_documents(saved_paths)
            st.sidebar.success(f"Added: {added} | Skipped (already indexed): {skipped}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        st.rerun()

    st.sidebar.divider()
    files = doc_manager.get_markdown_files()
    st.sidebar.caption(f"{len(files)} document(s) indexed")
    for f in files:
        st.sidebar.text(f"- {f}")

    st.sidebar.divider()
    if st.sidebar.button("Clear All Documents", use_container_width=True):
        doc_manager.clear_all()
        st.sidebar.warning("Cleared all documents")
        st.rerun()
