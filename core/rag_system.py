import uuid

from langchain_groq import ChatGroq

import config
from ingestion.vector_store import VectorStore
from ingestion.chunker import HierarchicalChunker
from rag_agent.tools import ToolFactory
from rag_agent.graph import create_agent_graph


class RAGSystem:

    def __init__(self, collection_name=config.COLLECTION_NAME):
        self.collection_name = collection_name
        self.vector_store = VectorStore()
        self.chunker = HierarchicalChunker()
        self.agent_graph = None
        self.thread_id = str(uuid.uuid4())
        self.recursion_limit = config.GRAPH_RECURSION_LIMIT

    def initialize(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

        self.vector_store.create_collection(self.collection_name)
        collection = self.vector_store.get_collection(self.collection_name)

        llm = ChatGroq(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            api_key=config.GROQ_API_KEY,
        )
        tools = ToolFactory(collection).create_tools()
        self.agent_graph = create_agent_graph(llm, tools)

    def get_config(self, thread_id=None):
        """`thread_id` should be per-conversation (e.g. one per Streamlit
        session), since a single RAGSystem/agent_graph instance is shared
        across sessions to avoid reloading the embedding model each time.
        """
        return {"configurable": {"thread_id": thread_id or self.thread_id}, "recursion_limit": self.recursion_limit}

    @staticmethod
    def new_thread_id() -> str:
        return str(uuid.uuid4())

    def delete_thread(self, thread_id=None):
        tid = thread_id or self.thread_id
        try:
            self.agent_graph.checkpointer.delete_thread(tid)
        except Exception as e:
            print(f"Warning: Could not delete thread {tid}: {e}")
