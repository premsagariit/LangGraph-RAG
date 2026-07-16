import os

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import streamlit as st

from core.rag_system import RAGSystem
from core.document_manager import DocumentManager
from ui.streamlit_chat import render_sidebar, stream_answer

st.set_page_config(page_title="Agentic RAG", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def get_rag_system():
    rag = RAGSystem()
    rag.initialize()
    return rag


rag_system = get_rag_system()
doc_manager = DocumentManager(rag_system)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = rag_system.new_thread_id()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📚 Agentic RAG")
st.caption("Hybrid retrieval + hierarchical chunking + a LangGraph tool-calling agent, served by Groq.")

render_sidebar(doc_manager)

if st.sidebar.button("New Chat", use_container_width=True):
    rag_system.delete_thread(st.session_state.thread_id)
    st.session_state.thread_id = rag_system.new_thread_id()
    st.session_state.chat_history = []
    st.rerun()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_text = st.chat_input("Ask a question about your documents...")
if user_text:
    st.session_state.chat_history.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_answer(rag_system, st.session_state.thread_id, user_text))
        except Exception as e:
            answer = f"Error: {e}"
            st.error(answer)

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
