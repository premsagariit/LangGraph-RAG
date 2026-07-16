import os

# --- Directory Configuration ---
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MARKDOWN_DIR = os.path.join(_BASE_DIR, "markdown_docs")
QDRANT_DB_PATH = os.path.join(_BASE_DIR, "qdrant_db")

# --- Qdrant Configuration ---
COLLECTION_NAME = "document_chunks"
SPARSE_VECTOR_NAME = "sparse"

# --- Model Configuration ---
DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
SPARSE_MODEL = "Qdrant/bm25"

# Groq (https://console.groq.com) — fast hosted inference, OpenAI-compatible API.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
LLM_MODEL = os.environ.get("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = 0

# Separate (cheaper/smaller) judge model for RAGAS, to reduce self-evaluation bias.
JUDGE_MODEL = os.environ.get("GROQ_JUDGE_MODEL", "llama-3.1-8b-instant")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# --- Retrieval Configuration ---
RETRIEVAL_SCORE_THRESHOLD = 0.4
DEFAULT_RETRIEVAL_K = 7
CHUNK_SEPARATOR = "\n\n<CHUNK_BOUNDARY>\n\n"

# --- Agent Configuration ---
MAX_TOOL_CALLS = 8
MAX_ITERATIONS = 10
GRAPH_RECURSION_LIMIT = 50
MAIN_HISTORY_MESSAGES_TO_KEEP = 4

# --- Terminal Execution Logging ---
EXECUTION_LOGGING_ENABLED = False
EXECUTION_LOG_MAX_CHARS = 1200
EXECUTION_LOG_USE_COLOR = True

# --- Hierarchical Chunking Configuration ---
# Each chunk keeps its H1/H2/H3 header path as metadata; the chunk content
# itself is a paragraph-sized slice of the section text (no separate parent store).
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
HEADERS_TO_SPLIT_ON = [
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3"),
]
