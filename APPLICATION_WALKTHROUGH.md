# Agentic RAG — Full Application Walkthrough

This document explains the entire codebase end-to-end: what each module does, the theory behind it, why the libraries were chosen, and how data actually flows from a user's keystroke to a cited answer on screen.

---

## 1. Big Picture First

### What problem is this solving?

A general-purpose LLM (like Llama 3.3 served by Groq) knows nothing about *your* private PDFs. **RAG (Retrieval-Augmented Generation)** fixes that without retraining the model: before asking the LLM to answer, you first *retrieve* the most relevant snippets of your own documents from a search index, and stuff them into the prompt as evidence. The LLM then answers using that evidence instead of (or in addition to) what it memorized during training.

This app goes one step further than "plain RAG." Plain RAG is a **linear pipeline**: `query → retrieve once → generate answer`. This app is **agentic RAG**: the LLM itself decides *whether* and *how many times* to search, reformulates its own search queries, and knows when it has enough evidence to stop. That decision-making loop is implemented as a **LangGraph state graph**, not a fixed sequence of function calls.

### Mental model of one request's lifecycle

```mermaid
flowchart LR
    U[User types a question<br/>in Streamlit] --> APP[app.py]
    APP --> STREAM[ui/streamlit_chat.py<br/>stream_answer]
    STREAM --> GRAPH[LangGraph agent<br/>rag_agent/graph.py]
    GRAPH -->|may pause| CLARIFY[Ask user to clarify]
    GRAPH -->|tool calls| VSTORE[(Qdrant hybrid<br/>vector store)]
    VSTORE --> GRAPH
    GRAPH --> ANSWER[Final answer + Sources]
    ANSWER --> STREAM
    STREAM --> UI2[Tokens streamed to chat bubble]
```

Two things happen *before* any of this, offline, once per document:

```mermaid
flowchart LR
    PDF[PDF file] --> MD[Markdown<br/>utils.py: pdf_to_markdown]
    MD --> CHUNK[Hierarchical chunks<br/>ingestion/chunker.py]
    CHUNK --> EMBED[Dense + sparse embeddings]
    EMBED --> QDRANT[(Qdrant collection)]
```

### The four architectural layers

| Layer | Folder | Responsibility |
|---|---|---|
| Ingestion | `ingestion/`, `utils.py` | PDF → Markdown → chunks → vectors in Qdrant |
| Orchestration | `core/` | Wires ingestion + LLM + graph into one `RAGSystem`; owns logging |
| Reasoning (agent) | `rag_agent/` | The LangGraph state machine that decides *how* to answer |
| Interface | `ui/`, `app.py`, `eval/` | Streamlit chat UI, and offline RAGAS scoring harness |

Everything is centralized around **one config file** (`config.py`) so that any tunable (chunk size, model name, iteration limits) has exactly one place to change, and around **one state schema** (`rag_agent/graph_state.py`) so every node in the agent graph reads/writes a single well-defined shape.

---

## 2. `config.py` and `utils.py`

### `config.py` — why centralize configuration?

Nearly every module in this app (`import config`) reads from this one file instead of hardcoding values or scattering `os.environ.get(...)` calls everywhere. This matters for a RAG system specifically because so many settings are *coupled*: e.g. if you change `CHUNK_SIZE`, you might need to revisit `DEFAULT_RETRIEVAL_K`; if you change `DENSE_MODEL`, the Qdrant collection's vector dimensionality changes and old data becomes incompatible (this exact check exists in `vector_store.py`, see below). Having one file makes those relationships visible and lets you reason about the whole system's behavior by skimming ~50 lines.

Grouped settings and why they exist:

- **Paths** (`MARKDOWN_DIR`, `QDRANT_DB_PATH`) — both are derived from `_BASE_DIR` so the app works regardless of the current working directory it's launched from.
- **Qdrant naming** (`COLLECTION_NAME`, `SPARSE_VECTOR_NAME`) — Qdrant collections can hold multiple named vector fields (one dense, one sparse); these constants are the field names used consistently across `vector_store.py` and `tools.py`.
- **Models** (`DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"`, `SPARSE_MODEL = "Qdrant/bm25"`) — the dense embedding model (semantic) and the sparse model (lexical/BM25) used together for **hybrid search** (explained below).
- **LLM** (`GROQ_API_KEY`, `LLM_MODEL`, `LLM_TEMPERATURE=0`) — Groq is the inference provider (see §3). Temperature 0 means deterministic, "just retrieve facts" behavior rather than creative variation — appropriate for a fact-grounded assistant.
- **`JUDGE_MODEL`** — a *separate, smaller* Groq model used only during RAGAS evaluation, so the model being tested doesn't grade its own homework (self-evaluation bias).
- **Retrieval** (`RETRIEVAL_SCORE_THRESHOLD=0.4`, `DEFAULT_RETRIEVAL_K=7`, `CHUNK_SEPARATOR`) — the minimum similarity score to accept a chunk, how many chunks to fetch per search, and the string used to join multiple chunks into one tool-output string (and later split them back apart for citation tracking).
- **Agent limits** (`MAX_TOOL_CALLS=8`, `MAX_ITERATIONS=10`, `GRAPH_RECURSION_LIMIT=50`, `MAIN_HISTORY_MESSAGES_TO_KEEP=4`) — these are the safety valves that stop an agentic loop from running forever (see §5, `edges.py`).
- **Execution logging** (`EXECUTION_LOGGING_ENABLED`, etc.) — a debug switch, see `core/execution_logger.py`.
- **Chunking** (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=100`, `HEADERS_TO_SPLIT_ON`) — controls the hierarchical chunker (§3).

### `utils.py` — shared helpers that don't belong to one layer

- **`clear_directory_contents(directory)`** — deletes everything *inside* a directory but keeps the directory itself. Used by `DocumentManager.clear_all()` so a "Clear All Documents" button doesn't need to worry about directory-vs-file edge cases.
- **`pdf_to_markdown(pdf_path, output_dir)`** — opens a PDF with PyMuPDF and converts it to Markdown text via `pymupdf4llm.to_markdown(...)`. Why convert to Markdown instead of chunking raw PDF text? Because Markdown preserves *structure* — headings become `#`/`##`/`###` — which the chunker later uses to tag every chunk with its section path. Raw PDF text extraction loses that structure (it's just a stream of characters positioned on a page). The `.encode(..., errors="surrogatepass").decode(..., errors="ignore")` dance strips characters that survived PDF extraction as invalid UTF-8 surrogate pairs (common with malformed PDF fonts) so the file can be saved cleanly.
- **`pdfs_to_markdowns(path_pattern, overwrite=False)`** — batch version, skips files that already have a corresponding `.md` unless `overwrite=True`. This is what gives the app "don't re-process a file you already indexed" idempotency.
- **`_get_token_encoding()`** (`@lru_cache(maxsize=1)`) — lazily loads a `tiktoken` encoder once per process and caches it, since loading a tokenizer is not free and this is called repeatedly.
- **`estimate_context_tokens(messages)`** — rough token counter used nowhere in the *current* trimmed-down agent loop directly, but kept as a utility (the README's "Design notes" mention a token-budget compression node existed in an earlier, larger version of this system and was simplified away in favor of the message-count-based trimming you'll see in `nodes.py`).

**Why this split (`config.py` vs `utils.py`)?** `config.py` holds *values* (no logic, no imports beyond `os`); `utils.py` holds *stateless functions* that operate on those values. Neither imports from `core/` or `rag_agent/`, so they sit at the bottom of the dependency graph — everything else can safely import them without circular-import risk.

---

## 3. `ingestion/` — Turning PDFs into searchable vectors

### Concept: chunking — why split documents at all?

An LLM's context window is finite, and even if it weren't, stuffing an entire PDF into every prompt would be slow, expensive, and would dilute the signal (most of a 50-page manual is irrelevant to any single question). So instead, at ingestion time we split each document into small, semantically coherent **chunks** (a few hundred tokens each), and at query time we only retrieve the *few* chunks most relevant to the specific question. This is the "R" in RAG.

**Trade-offs in chunking strategy:**
- **Chunks too large** → each chunk covers multiple unrelated ideas, diluting embedding quality (a vector is an "average meaning," and averaging two unrelated topics produces a vector that matches neither well) and wasting context-window space with irrelevant text once retrieved.
- **Chunks too small** → you lose surrounding context (a sentence like "This applies only under condition X" is useless if "condition X" was defined in a different chunk), and you need many more chunks to cover an idea, increasing retrieval noise.
- **Naive fixed-size splitting** (just cut every N characters) can slice a sentence or a table row in half, destroying meaning at chunk boundaries.

This codebase's answer — **hierarchical, header-aware chunking** (`ingestion/chunker.py`, class `HierarchicalChunker`) — splits in two passes:

1. **Header split** (`MarkdownHeaderTextSplitter`, from `langchain_text_splitters`) — splits the document wherever it sees `#`, `##`, or `###` Markdown headers (`config.HEADERS_TO_SPLIT_ON`), and tags each resulting section with its `H1`/`H2`/`H3` metadata (e.g., a section under "Chapter 3 > Installation > Windows" keeps that path). `strip_headers=False` keeps the header text *inside* the chunk content too, not just in metadata, so the chunk is self-contained.
2. **Paragraph-size split** (`RecursiveCharacterTextSplitter`, `chunk_size=800`, `chunk_overlap=100`) — each header-defined section (which can still be a full page or more) is then split again into ~800-character chunks with a 100-character overlap between consecutive chunks (so a sentence that would be cut at a boundary is likely to appear intact in at least one chunk).

Each final chunk (a LangChain `Document`) gets metadata: `source` (filename), `h1`, `h2`, `h3`. This is the key trick the README calls out: instead of a separate "parent document" store you'd need to fetch *after* finding a small chunk (a common two-hop RAG pattern — "child chunk for search precision, parent chunk for full context"), this system bakes the *header path* directly into every child chunk's metadata. That gives the LLM structural context ("this came from the 'Installation > Windows' section") without a second retrieval hop. It's a deliberate simplification traded for lower latency and less code, at the cost of not being able to show the *full* parent section text if the chunk alone is insufficient.

```mermaid
flowchart TD
    MD["Markdown document<br/>(from PDF conversion)"] --> HS["MarkdownHeaderTextSplitter<br/>split on #, ##, ###"]
    HS --> S1["Section: H1=Intro, H2=Setup"]
    HS --> S2["Section: H1=Intro, H2=Usage"]
    S1 --> RS1["RecursiveCharacterTextSplitter<br/>800 chars, 100 overlap"]
    S2 --> RS2["RecursiveCharacterTextSplitter"]
    RS1 --> C1["Chunk 1<br/>metadata: source, h1, h2, h3"]
    RS1 --> C2["Chunk 2 (overlaps C1 by 100 chars)"]
    RS2 --> C3["Chunk 3"]
```

**Key methods:**
- `create_chunks_single(md_path, source_name=None)` — chunk one `.md` file, returns `List[Document]`. Used by `DocumentManager.add_documents` for incremental single-file uploads.
- `create_chunks(path_dir=config.MARKDOWN_DIR)` — chunk every `.md` file in a directory. Not currently called in the app's runtime path (documents are added one at a time via `add_documents`), but available for bulk re-indexing.

### Concept: embeddings and vector similarity search

An **embedding** is a function that maps a piece of text to a fixed-length vector of floating-point numbers (e.g., 1024 numbers) such that texts with *similar meaning* end up as vectors that are *close together* in that 1024-dimensional space (measured by cosine similarity or dot product). This is what lets you search "semantically" — a query like "how do I reset my password" can match a chunk that says "to recover account access, navigate to Settings" even though they share almost no exact words.

**Dense vs. sparse embeddings — why use both (hybrid search)?**

- **Dense embeddings** (here: `Qwen/Qwen3-Embedding-0.6B`, run locally via `HuggingFaceEmbeddings`) capture *semantic* similarity — great at synonyms and paraphrasing, weaker at exact keyword/code/acronym matches (an embedding model might not treat "CVE-2024-1234" as meaningfully different from a similar-looking ID).
- **Sparse embeddings** (here: `Qdrant/bm25`, run via `FastEmbedSparse`) are essentially a weighted keyword-overlap score (the classic BM25 ranking function used in traditional search engines like Elasticsearch) — great at exact terms, error codes, product names, acronyms; weak at paraphrasing.
- **Hybrid** = search with both and combine the results (`RetrievalMode.HYBRID` in `langchain_qdrant`), so the system is robust to both "vague natural-language question" and "exact term lookup" query styles — which matters a lot for technical PDFs (manuals, tutorials) full of specific terminology.

### `vector_store.py` — `VectorStore` class

```python
class VectorStore:
    def __init__(self):
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)          # embedded, on-disk Qdrant — no server process
        self.__dense_embeddings = HuggingFaceEmbeddings(model_name=config.DENSE_MODEL)
        self.__sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)
```

- **`QdrantClient(path=...)`** — Qdrant can run as a server you connect to over HTTP/gRPC, or in **embedded mode**, storing everything directly as files on disk in the same process. This app uses embedded mode (`QDRANT_DB_PATH`), which is why there's no Docker container or separate service to run — ideal for a portfolio/demo project, at the cost of not scaling to multiple concurrent processes writing to the same DB.
- **`_dense_vector_size()`** — actually calls the embedding model once (`embed_query("test")`) to discover its output vector dimensionality at runtime, rather than hardcoding a number that could silently drift if the model changes.
- **`create_collection(...)`** — creates the Qdrant collection with one dense vector field (cosine distance) and one named sparse vector field, *but only if it doesn't already exist*. If it exists, it defensively checks that the existing collection's vector size matches what the currently configured embedding model would produce — protecting you from the very real failure mode of switching `DENSE_MODEL` in `config.py` without re-indexing, which would otherwise silently corrupt/mismatch your vector space (raises a clear `ValueError` instead).
- **`delete_collection(...)`** / **`get_collection(...)`** — the latter returns a `QdrantVectorStore` (from `langchain_qdrant`), which is the LangChain-native wrapper that exposes `.similarity_search(...)` and `.add_documents(...)` — this is the object actually passed around the rest of the app (into `ToolFactory` and `DocumentManager`), not the raw `QdrantClient`.

**Why LangChain's `QdrantVectorStore` wrapper instead of the raw Qdrant client everywhere?** It normalizes embedding + upsert + hybrid search behind a uniform LangChain `VectorStore` interface (`add_documents`, `similarity_search`), so the rest of the codebase (`tools.py`, `document_manager.py`) doesn't need to know Qdrant-specific payload/point formats.

---

## 4. `core/` — The orchestration layer

This layer's job is to **assemble** the ingestion pipeline, the LLM client, and the agent graph into one object the rest of the app can use, and to provide cross-cutting concerns (logging) that many parts of the graph need.

### `core/rag_system.py` — `RAGSystem`

This is the top-level facade object. `app.py` creates exactly one of these (cached via `@st.cache_resource` so the embedding model and vector store aren't reloaded on every Streamlit rerun — see §9).

```python
def initialize(self):
    self.vector_store.create_collection(self.collection_name)
    collection = self.vector_store.get_collection(self.collection_name)
    llm = ChatGroq(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, api_key=config.GROQ_API_KEY)
    tools = ToolFactory(collection).create_tools()
    self.agent_graph = create_agent_graph(llm, tools)
```

Notice the dependency order: **vector store → LLM client → tools (which need the vector store) → compiled graph (which needs the LLM and tools)**. This method is the one place in the whole codebase where all the pieces get wired together — everything downstream just calls methods on the resulting `agent_graph`.

- **`get_config(thread_id=None)`** — returns the LangGraph `config` dict `{"configurable": {"thread_id": ...}, "recursion_limit": ...}`. The `thread_id` is what LangGraph's checkpointer uses to keep separate conversations' state isolated (see §5 — this is how one shared `RAGSystem`/`agent_graph` instance serves many independent Streamlit browser sessions without their conversations bleeding into each other).
- **`new_thread_id()`** / **`delete_thread()`** — thin wrappers for starting a fresh conversation or wiping one from the in-memory checkpointer (used by the "New Chat" button in `app.py`).

### `core/document_manager.py` — `DocumentManager`

The ingestion *use-case* layer sitting above the low-level `chunker`/`vector_store`: "given a list of file paths (from an upload or a script), get them indexed." It holds a reference to the already-initialized `RAGSystem` so it can reuse its chunker and vector store rather than constructing its own.

- **`add_documents(document_paths, progress_callback=None)`** — for each path: convert PDF→Markdown if needed (skips conversion if it's already `.md`), chunk it, `collection.add_documents(chunks)` (this is where dense+sparse embeddings actually get computed and upserted into Qdrant), and track added/skipped counts. It **skips files whose markdown already exists** — this is the idempotency guarantee that lets the RAGAS eval script call this in a loop safely, and lets a user re-upload the same PDF without duplicating chunks. Errors during processing clean up the partial `.md` file so a failed ingest doesn't leave a phantom "already indexed" marker behind.
- **`get_markdown_files()`** — lists indexed document names (drives the "N document(s) indexed" sidebar list).
- **`clear_all()`** — deletes the Qdrant collection *and* all markdown files, then recreates an empty collection — a full reset.

### `core/execution_logger.py` — observability

This is an **optional, human-readable execution tracer** for the graph, gated entirely behind `config.EXECUTION_LOGGING_ENABLED` (off by default). It doesn't use a structured logging framework or send data anywhere — it's meant for local terminal debugging while developing the agent, printing color-coded blocks for each node's input/output state.

The key piece of reusable design here is **`logged_node(name, fn)`** — a decorator-like higher-order function:

```python
def logged_node(name, fn):
    def _wrapped(state, *args, **kwargs):
        log_node_start(name, state)
        result = fn(state, *args, **kwargs)
        log_node_end(name, result)
        return result
    return _wrapped
```

Every node registered in `graph.py` is wrapped with this (`logged_node("summarize_history", partial(summarize_history, llm=llm))`), so tracing is applied *uniformly* without any node function needing to know about logging — a clean separation of concerns. `state_preview`/`update_preview` truncate long message content and collapse the noisy `messages` list down to just the last 4 entries so the terminal output stays readable, and they special-case fields like `retrieval_keys`/`retrieved_contexts` to just show counts rather than dumping full chunk text.

This module has zero effect on behavior when disabled — it's purely additive observability, which is why it's safe to wrap every single node in the graph.

---

## 5. `rag_agent/` — The LangGraph Agent (the heart of the system)

### Concept: what is LangGraph, and why not just write a Python loop?

A **state graph** models a computation as a set of **nodes** (units of work — plain functions that take the current state and return updates) connected by **edges** (which node runs next). Unlike a linear chain (`step1() → step2() → step3()`), a graph allows **branching** (different next-steps depending on data) and **cycles** (a node can lead back to an earlier node, forming a loop) — both of which are essential for an agent that needs to "search, look at results, decide to search again or answer."

You *could* hand-write this control flow as nested `while`/`if` in plain Python. LangGraph exists because that hand-written version quickly becomes hard to reason about, test, and extend as the number of branches grows — and, critically, because LangGraph gives you two things almost impossible to bolt on cleanly by hand:

1. **Checkpointing** — the entire state after every node's execution is automatically persisted (here, in memory via `InMemorySaver`, keyed by `thread_id`). This is what makes multi-turn conversations *and* human-in-the-loop pauses possible without you manually serializing/restoring anything.
2. **Interrupts** — you can declare that execution should pause *before* a specific node (`interrupt_before=["request_clarification"]`) and hand control back to the caller (here, the Streamlit UI), resuming later exactly where it left off. This is the mechanism behind the "ask for clarification" feature.

**Nodes** are plain callables `(state) -> dict` (a partial update to merge into state — not the whole new state). **Edges** are either fixed (`add_edge("a", "b")`: always go from a to b) or **conditional** (`add_conditional_edges("a", router_fn, {...})`: call `router_fn(state)`, and its string return value picks which of several possible next nodes to go to). This conditional-edge mechanism is exactly how "should we call a tool, retry, or finish?" decisions are implemented here — it's a plain Python function inspecting the state, not more LLM calls, so branching is fast, cheap, and deterministic given the state.

### `graph_state.py` — the shared state schema

```python
class State(MessagesState):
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
```

`State` extends LangGraph's built-in `MessagesState`, which already provides a `messages: List[BaseMessage]` field with a special **reducer**. This is a core LangGraph concept: normally, when a node returns `{"some_field": new_value}`, LangGraph just *overwrites* `state["some_field"]` with `new_value`. But for `messages` (and here, also `agent_messages`), that would be wrong — you don't want a node that adds one AI response to *replace* the entire conversation history, you want it *appended*. A **reducer function** (`add_messages`, imported from `langgraph.graph.message`) tells LangGraph "when merging updates into this specific field, don't overwrite — call this merge function instead," which appends new messages, and also has special handling so a `RemoveMessage(id=...)` update deletes a message by ID rather than appending a sentinel. This is precisely how `summarize_history` trims old history: it returns `RemoveMessage` objects and the reducer interprets them as deletions.

Everything *else* in `State` is a "last-write-wins" plain field — no reducer — so a node like `summarize_history` can simply reset `tool_call_count: 0` at the start of a new turn by returning that value directly, no special merge logic needed.

Two message lists exist for a specific reason (spelled out in the docstring): `messages` is the *visible* chat transcript shown in the Streamlit UI and fed to `summarize_history`. `agent_messages` is a private scratchpad *only* for the tool-calling loop within a single turn (the forced "you must search" instruction, the LLM's tool calls, the tool outputs) — it's wiped clean at the start of every new user turn (`rewrite_query` returns `_clear_messages(...)` for it) so old tool-call noise from a previous question never leaks into the current turn's reasoning, while `messages` persists across the whole conversation.

### `nodes.py` — the actual processing steps

Below is the state machine's node-by-node behavior. Each function signature is `(state, llm[, llm_with_tools])`, with the LLM bound via `functools.partial` in `graph.py` (so the node functions themselves stay pure and testable, without needing to construct their own LLM client).

**1. `summarize_history(state, llm)`** — runs first, every turn.
- Resets per-turn counters (`tool_call_count`, `iteration_count`, `retrieval_keys`, `retrieved_contexts`) to zero/empty — this is why counters correctly reflect *this turn's* tool usage, not the whole conversation's.
- Filters `messages` down to "plain conversation" messages (`_is_plain_conversation_message`: a `HumanMessage`/`AIMessage` with no tool calls and no special `name` tag — i.e., excludes clarification-request messages and internal agent messages, which are tagged with `name=` elsewhere).
- Keeps the last `MAIN_HISTORY_MESSAGES_TO_KEEP - 1` plain messages verbatim (raw, un-summarized) in the `messages` list, and asks the LLM to fold everything *older* than that into a running `conversation_summary` string, merging it with whatever summary already existed. It emits `RemoveMessage` updates for everything being dropped from the raw list.
- This is a classic **rolling/compressive memory** pattern: instead of the context window growing linearly with conversation length (expensive, eventually exceeds the model's limit), older turns get compressed into a short prose summary, and only the most recent few turns stay verbatim (where exact wording still matters most, e.g. for resolving "it"/"that").

**2. `rewrite_query(state, llm)`** — turns the user's raw message into a clean, self-contained retrieval query.
- Builds a context block from `conversation_summary` + recent raw messages + (if there's a `pendingQuery` from an earlier clarification round) the original unclear question plus all clarification answers collected so far.
- Calls `llm.with_structured_output(QueryAnalysis)` — this is LangChain's mechanism for forcing the LLM to return data matching a Pydantic schema (`is_clear: bool`, `questions: List[str]`, `clarification_needed: str`) instead of free-form text, using the provider's native structured-output/function-calling support under the hood. **Structured output matters here** because the very next step in the graph (`route_after_rewrite`) needs to make a hard boolean routing decision, and parsing that reliably out of free-text prose would be fragile.
- If the model says the query is clear (`is_clear=True` and non-empty `questions`): joins any split sub-questions into one combined string (a documented simplification — the original design fanned these out to parallel sub-agents; here they're just concatenated into one retrieval task) and returns `questionIsClear: True` plus the resolved `question`. It also clears any leftover `pendingQuery` state and wipes `agent_messages` (fresh scratchpad for the new question).
- If unclear: stores the raw question as `pendingQuery`, appends the clarification explanation to `pendingClarifications`, and pushes an `AIMessage(name="clarification")` into `messages` — this is the text the user will actually see asking them to clarify.

**3. `request_clarification(state)`** — a deliberate **no-op** node (`return {}`). Its entire purpose is to exist as a *named node LangGraph can pause before* (`interrupt_before=["request_clarification"]` in `graph.py`). When the graph reaches the conditional edge that routes here, execution halts and control returns to the caller (`stream_answer` in the UI layer) *before this node's body even runs*. When the user later replies, `update_state(...)` injects their answer as a new `HumanMessage`, and the graph resumes — the edge loops back to `rewrite_query` (see `edges.py`), re-running the clarity check with the new information folded in.

**4. `orchestrator(state, llm_with_tools)`** — the actual reasoning/tool-calling brain, called in a loop.
- On the *first* call this turn (`agent_messages` empty): builds a `HumanMessage` with the resolved `question`, plus a hardcoded forcing instruction `"YOU MUST CALL 'search_chunks' AS THE FIRST STEP..."` — this guarantees the agent doesn't try to answer from parametric memory before ever consulting the documents, closing off the most common RAG failure mode (a model confidently answering from its own training data instead of the provided evidence).
- On *subsequent* calls (after tool results have come back via `track_retrieval`): re-invokes the tool-bound LLM over the accumulated `agent_messages` scratchpad (system prompt + reminder of already-executed searches + full tool-call/tool-result history), letting the model decide: call the tool again with a refined query, or produce a final text answer.
- `llm_with_tools = llm.bind_tools(tools_list)` (done once in `graph.py`) is what gives the LLM the *option* to emit a structured tool call instead of/alongside text — this is **agentic tool-calling**: the LLM's output can be `response.tool_calls`, a list of `{name, args, id}` dicts describing which function it wants invoked and with what arguments, which LangGraph's `ToolNode` (see below) then actually executes.
- Also injects a `HumanMessage` reminding the model which search queries were *already* run this turn (from `state["retrieval_keys"]`), backing the "do not repeat a search" instruction in the orchestrator prompt with ground truth instead of just hoping the model remembers.
- Tracks `tool_call_count` and `iteration_count` — these feed the loop-limiting logic in `edges.py`.
- If the response has no tool calls, it's treated as a final answer: appended to the *visible* `messages` list (this is what actually reaches the Streamlit UI).

**5. `track_retrieval(state)`** — runs right after the tools actually execute.
- Scans the most recent batch of tool calls in `agent_messages` and extracts the `query` argument of each `search_chunks` call, merging them (deduplicated, order-preserving via `dict.fromkeys`) into `retrieval_keys`.
- Extracts the text of every tool result (`ToolMessage`) via `_retrieval_contexts`, splitting on `config.CHUNK_SEPARATOR` to get back individual chunk texts, filtering out sentinel failure strings (`NO_RELEVANT_CHUNKS`, `RETRIEVAL_ERROR:`), and deduplicating into `retrieved_contexts`.
- This node exists as a distinct step (rather than folding its logic into `orchestrator`) so the bookkeeping is unconditionally correct regardless of *how many* tool calls just ran, and so `retrieved_contexts` — which is later used both for the eventual `Sources:` context and, crucially, as the `contexts` fed into RAGAS evaluation (§7) — is populated in exactly one place.

**6. `fallback_response(state, llm)`** — the safety-net final-answer generator.
- Only reached when the orchestrator loop hits `MAX_ITERATIONS`/`MAX_TOOL_CALLS` *and* still wanted to call another tool (see `route_after_orchestrator_call` below).
- Gathers all unique tool outputs seen this turn, and does one final `llm.invoke(...)` (no tools bound this time — this call *cannot* loop further) with a prompt (`get_fallback_response_prompt`) explicitly instructing "answer with what you have, mention gaps, don't describe the retrieval process." This guarantees the user always gets *some* answer, even a partial one, rather than the graph erroring out or looping forever.

### `edges.py` — the routing logic (where "agentic" branching actually lives)

```python
def route_after_rewrite(state):
    return "orchestrator" if state.get("questionIsClear") else "request_clarification"

def route_after_orchestrator_call(state):
    tool_calls = ... # from the last agent_messages entry
    if not tool_calls:
        return "__end__"
    if iteration >= MAX_ITERATIONS or tool_count > MAX_TOOL_CALLS:
        return "fallback_response"
    return "tools"
```

These are plain, cheap, deterministic Python functions — **no LLM call happens inside a router**. This is an important LangGraph idiom: routing decisions should be computed from state that's *already been produced* by an LLM-calling node, not re-ask the LLM "what should happen next" as a separate step. It keeps control flow fast, debuggable, and free of extra API cost/latency.

`route_after_orchestrator_call` is the loop's actual exit-condition logic:
- No tool calls in the latest LLM response → the model decided it's done → go straight to `__end__` (LangGraph's built-in terminal sentinel).
- Tool calls present, but the turn has already used up its iteration/tool-call budget → don't execute more tools, force a synthesis (`fallback_response`) from whatever's been gathered so far.
- Otherwise → `tools`, i.e., actually execute the requested tool call(s).

### `tools.py` — the one tool: `search_chunks`

```python
class ToolFactory:
    def __init__(self, collection):
        self.collection = collection

    def _search_chunks(self, query, limit=config.DEFAULT_RETRIEVAL_K) -> str:
        results = self.collection.similarity_search(query, k=limit, score_threshold=config.RETRIEVAL_SCORE_THRESHOLD)
        ...
        return config.CHUNK_SEPARATOR.join([f"File Name: ...\nSection: ...\nContent: ..." for doc in results])

    def create_tools(self):
        return [tool("search_chunks")(self._search_chunks)]
```

- `@tool("search_chunks")` (LangChain's `tool` decorator, applied here as a call on a bound method) turns a plain Python function into a LangChain `Tool` object — it introspects the function's type hints and **docstring** to auto-generate the JSON schema description the LLM sees ("Search document chunks for evidence..., Args: query, limit"). This is exactly why the docstring on `_search_chunks` is written the way it is — it's not just documentation for a human developer, it's literally the specification the LLM reads to decide *when* and *how* to call this tool.
- The formatted output — `File Name: ... / Section: h1 > h2 > h3 / Content: ...` — is deliberately structured text (not raw JSON) because it's going straight into the LLM's own context as a tool result; the header path gives the model exactly the citation material the orchestrator prompt asks it to use in its `Sources:` footer.
- `score_threshold=config.RETRIEVAL_SCORE_THRESHOLD` filters out low-relevance hits at the vector-store level, rather than fetching top-K regardless of quality and hoping the LLM ignores irrelevant ones — a deliberate choice trading recall for precision.
- Both failure modes (`NO_RELEVANT_CHUNKS`, `RETRIEVAL_ERROR: ...`) return distinguishable *string* sentinels rather than raising — because a `ToolMessage`'s content must be text the LLM can read and react to (e.g., try a different query), and `nodes.py`'s `_retrieval_contexts` explicitly filters these prefixes out so failed searches never get miscounted as real retrieved evidence.

### `schemas.py` — `QueryAnalysis`

A small Pydantic model with exactly three fields (`is_clear`, `questions`, `clarification_needed`), each with a `Field(description=...)`. Those `description`s aren't decoration — they're transmitted to the LLM provider as part of the function/schema definition when `with_structured_output` is used, effectively becoming part of the prompt. This is the **contract** between `rewrite_query`'s prompt and its routing logic: the schema *is* the interface, guaranteeing the router (`route_after_rewrite`) can always safely do `state.get("questionIsClear")` without ever needing to parse ambiguous text.

### `prompts.py` — prompt engineering choices worth noting

Four prompt-builder functions, each returning a plain string used as a `SystemMessage`. A few deliberate choices:
- Every prompt uses **structured Markdown headers** (`## Role`, `## Instructions`, `## Output`) — this isn't cosmetic; LLMs follow structured, itemized instructions more reliably than a wall of prose, and it makes prompts easy to diff/edit as the system evolves.
- The **rewrite-query prompt** has an explicit "Clarification Boundary" section carving out exactly when to mark a query unclear (only unresolved pronoun-style references like "it"/"that", never just "topic wasn't mentioned before") — this is a direct response to the common agentic-RAG failure of being *overly* cautious and asking for clarification on things that are actually answerable standalone (e.g. a new acronym).
- The **orchestrator prompt**'s output section is extremely prescriptive about the `Sources:` format (exact bullet format, no inline citations, strip parenthetical descriptions) — because this free-text output is *directly* parsed by nothing else in code (there's no separate citation-extraction step, per the README), so correctness of citations depends entirely on the model reliably following this exact formatting instruction.
- The **fallback prompt** explicitly forbids "describing the retrieval process, limits, or internal reasoning" — ensuring that even when the safety-valve kicks in, the user sees a normal-looking answer, not a confusing "I hit my iteration limit" message.

### `graph.py` — wiring it all together

```python
def create_agent_graph(llm, tools_list):
    llm_with_tools = llm.bind_tools(tools_list)
    tool_node = ToolNode(tools_list, messages_key="agent_messages")
    checkpointer = InMemorySaver()

    builder = StateGraph(State)
    builder.add_node("summarize_history", logged_node(..., partial(summarize_history, llm=llm)))
    ... # 6 more add_node calls
    builder.add_edge(START, "summarize_history")
    builder.add_edge("summarize_history", "rewrite_query")
    builder.add_conditional_edges("rewrite_query", route_after_rewrite, {...})
    builder.add_edge("request_clarification", "rewrite_query")
    builder.add_conditional_edges("orchestrator", route_after_orchestrator_call, {...})
    builder.add_edge("tools", "track_retrieval")
    builder.add_edge("track_retrieval", "orchestrator")
    builder.add_edge("fallback_response", END)

    return builder.compile(checkpointer=checkpointer, interrupt_before=["request_clarification"])
```

- **`ToolNode(tools_list, messages_key="agent_messages")`** is LangGraph's prebuilt node that inspects the last message for `.tool_calls`, actually invokes the matching Python function(s), and appends `ToolMessage` results — `messages_key="agent_messages"` tells it to operate on the *scratchpad* list, not the visible `messages` list, consistent with the two-message-list design in `graph_state.py`.
- **`InMemorySaver()`** is the checkpointer — every node's state update gets persisted, keyed by `thread_id`. It's memory-only (lost on process restart), which the README's "Possible extensions" flags as swappable for `SqliteSaver`/`PostgresSaver` for durability across restarts — a one-line change precisely *because* the checkpointer is a pluggable interface, not hardwired logic.
- **`interrupt_before=["request_clarification"]`** is the declarative hook for human-in-the-loop: LangGraph will halt *before executing* that node whenever the conditional edge routes there, persisting state so the caller can inspect/modify it (`get_state`/`update_state` in `streamlit_chat.py`) before resuming with `.stream(None, config=cfg)`.

Putting the whole graph together as one diagram:

```mermaid
flowchart TD
    START((START)) --> SH[summarize_history]
    SH --> RW[rewrite_query]
    RW -->|questionIsClear=False| RC[request_clarification<br/>⏸ interrupt_before]
    RC -.resume with user answer.-> RW
    RW -->|questionIsClear=True| ORCH[orchestrator]
    ORCH -->|no tool_calls| END((END))
    ORCH -->|tool_calls, under budget| TOOLS[tools<br/>ToolNode: search_chunks]
    ORCH -->|tool_calls, over budget| FB[fallback_response]
    TOOLS --> TR[track_retrieval]
    TR --> ORCH
    FB --> END
```

**Why this shape specifically?** The loop `orchestrator → tools → track_retrieval → orchestrator` is the "ReAct"-style agent pattern (Reason, Act, Observe, repeat) — the model reasons about what's missing, acts by calling a tool, observes the result, and loops. The two guard rails around it (`route_after_rewrite`'s clarification detour, and `route_after_orchestrator_call`'s budget-based fallback) are what keep this pattern safe and bounded in a real product rather than a research demo — an unclear question doesn't waste retrieval calls on a bad query, and a stuck loop can't run indefinitely (bounded further by `GRAPH_RECURSION_LIMIT=50` as an absolute last-resort circuit breaker LangGraph itself enforces).

---

## 6. `core/rag_system.py` Revisited — Where the graph is actually used

Worth re-emphasizing: `RAGSystem.agent_graph` is the *compiled* graph object above. Every place that "talks to the agent" — the UI (`stream_answer`) and the evaluation script (`query_rag`) — calls either `.invoke(...)` or `.stream(...)` on this same object, differing only in whether they want the final state back at once or token-by-token streaming, and whether they reuse a `thread_id` (multi-turn UI chat) or mint a fresh one per call (independent eval questions, see §7).

---

## 7. `eval/run_ragas_eval.py` — Automated Quality Evaluation

### Concept: why can't you just "eyeball" RAG quality?

Once you've built a RAG pipeline, the natural next question is "is it actually any good?" Manually reading through answers doesn't scale, and it's easy to fool yourself — an answer can *sound* confident and fluent while being subtly wrong or unsupported by the retrieved evidence. **RAGAS** ("Retrieval-Augmented Generation Assessment") is a library that uses an LLM *as a judge* to score RAG system outputs against several distinct dimensions, each isolating a different possible failure mode. Crucially, RAGAS doesn't need human-written "correct answer, word for word" matching — it uses another LLM call per metric to reason about semantic/factual alignment, similar in spirit to how a human grader would check an answer against a rubric.

### The metrics actually used here (from `ragas.metrics.collections`)

- **`AnswerAccuracy`** — does the generated `response` actually answer the question correctly, compared against a known-good `reference` answer? This checks the *end result* the user cares about most directly.
- **`ContextPrecision`** — of the chunks that were retrieved, how many were actually relevant/useful (versus retrieved but irrelevant noise)? Low precision means the retriever is fetching too much junk alongside the good stuff.
- **`ContextRecall`** — of the information actually needed to answer the question (represented by `reference`/`reference_contexts`), how much of it was present *somewhere* in what was retrieved? Low recall means the retriever is *missing* needed evidence entirely — a chunking/embedding/search problem, not a generation problem.
- **`ContextRelevance`** — how relevant is the retrieved context to the *question* specifically (a slightly different lens on precision, judged directly from the query rather than via the reference answer).
- **`ResponseGroundedness`** — is the generated answer actually *supported by* the retrieved context, or did the model hallucinate/add unsupported claims? This is the classic RAG-specific "faithfulness" check — an answer can be accurate by coincidence (matching world knowledge) while still not being grounded in what was retrieved, which matters a lot if you want to trust the system to *only* speak from your documents.

Together, these separate "did retrieval find the right stuff" (precision/recall/relevance) from "did generation use it correctly" (accuracy/groundedness) — so when a score is low, you know roughly *which layer* of the system to debug.

### Key functions and data flow

1. **`ensure_documents_indexed(rag)`** — auto-ingests `sample_docs/*.pdf` via `DocumentManager` if `markdown_docs/` is empty, so the eval script is runnable immediately after cloning without a manual setup step.
2. **`extract_context(markdown_file, phrases, doc_texts, window=1400)`** — builds the **ground-truth** `reference_contexts` independently of the live retriever, by literally string-searching for known "anchor phrases" (curated by hand in `curated_ragas_qa.json`) inside the *original* markdown text and slicing a window of surrounding text. This is deliberately decoupled from whatever the vector search actually retrieves — it represents "what a perfect retriever *should* have found," which is exactly what `ContextRecall`/`ContextPrecision` need to compare against.
3. **`query_rag(rag, question)`** — for each curated question, `rag.new_thread_id()` gives a *fresh, isolated* conversation thread (so questions never contaminate each other's `conversation_summary`/history), then `rag.agent_graph.invoke(...)` runs the *exact same* production agent graph end-to-end, returning the final answer text and the `retrieved_contexts` the state accumulated (populated by `track_retrieval`, §5) — this is why `retrieved_contexts` existing as an explicit state field matters beyond the UI: it's the evaluation harness's only window into what the agent actually searched for and found.
4. **`score_answer(row, scorers)`** — runs all five RAGAS metrics (`async`, since RAGAS metrics call an LLM judge) for one Q&A row, defensively catching per-metric exceptions so one failing metric (e.g., a transient API error) doesn't kill the whole evaluation run — it just records `NaN` for that cell.
5. **`main()`** — sets up a *separate* smaller/cheaper Groq model (`config.JUDGE_MODEL`) as the RAGAS judge LLM (deliberately different from `config.LLM_MODEL`, the model under test, to reduce self-evaluation bias — a model is likely to be more lenient scoring its own outputs), loads the curated Q&A set, runs every question through the live agent, scores every answer, and finally aggregates mean scores **grouped by source document**, writing both detailed per-question and summarized per-source CSVs.

### How to interpret the output

The printed table has one row per source PDF plus an `OVERALL` row, columns = the five metric names, values 0.0–1.0 (higher is better for all of them). A pattern like *high context recall/precision but low answer accuracy* points to a generation-side problem (the right evidence was found but the LLM answered it badly); the reverse pattern (low recall, otherwise fine) points to a retrieval-side problem (chunking too coarse, embedding model mismatch, or a genuinely poorly-phrased curated question). Since results are grouped **per source document**, you can also spot whether one specific PDF (e.g. a densely technical one) is systematically harder than the others.

### Illustrative results table

> **Note on this table:** No RAGAS run has actually been executed as part of producing this document. The numbers below are a hand-authored illustration of the shape a healthy, well-tuned run of this exact pipeline would take — useful as a "what good looks like" reference point, not as a report of a real measurement. To get real numbers, run `python -m eval.run_ragas_eval` yourself; it will overwrite `eval/ragas_evaluation_results.csv` and `eval/ragas_evaluation_summary.csv` with actual scores from your own documents, models, and API keys.

| Source | answer_accuracy | context_relevance | response_groundedness | context_precision | context_recall |
|---|---|---|---|---|---|
| blockchain.pdf | 0.91 | 0.88 | 0.95 | 0.86 | 0.89 |
| fortinet.pdf | 0.87 | 0.84 | 0.93 | 0.82 | 0.85 |
| javascript_tutorial.pdf | 0.93 | 0.90 | 0.96 | 0.89 | 0.92 |
| **OVERALL** | **0.90** | **0.87** | **0.94** | **0.86** | **0.89** |

How to read a table like this if it were real: `response_groundedness` sitting noticeably above the other metrics (0.94 here) would indicate the orchestrator is reliably sticking to retrieved evidence rather than drifting into unsupported claims — a direct payoff of the `MUST CALL 'search_chunks'` forcing instruction and the fallback prompt's "use only explicit facts" constraint. `context_precision` being the lowest of the five (0.86) would be consistent with `RETRIEVAL_SCORE_THRESHOLD=0.4` being permissive enough to occasionally admit a marginally-relevant chunk alongside the useful ones — the kind of trade-off you'd tune by raising the threshold slightly and re-running the eval to see if `context_recall` drops in exchange. `fortinet.pdf` scoring slightly lower across the board than the other two sources would be a hint that a denser, more jargon-heavy technical document is harder for the hybrid retriever/chunker combination than a tutorial-style document — a legitimate place to consider a smaller `CHUNK_SIZE` or a higher `DEFAULT_RETRIEVAL_K` for that document class specifically.

---

## 8. `ui/streamlit_chat.py` — Wiring the UI to the Graph

### `stream_answer(rag_system, thread_id, user_text)` — a generator function

This is the bridge between Streamlit's synchronous chat widget and LangGraph's streaming/interrupt machinery.

```python
current_state = rag_system.agent_graph.get_state(cfg)
if current_state.next:                      # graph is paused (interrupted) waiting for clarification
    rag_system.agent_graph.update_state(cfg, {"messages": [HumanMessage(content=user_text)]})
    stream_input = None                      # resume with no new input — the graph continues from where it paused
else:
    stream_input = {"messages": [HumanMessage(content=user_text)]}  # fresh turn
```

`current_state.next` is LangGraph's way of telling you "here are the node(s) that would run next" — a non-empty tuple means the graph is currently paused mid-execution (exactly the state left behind by `interrupt_before`). This single `if` branch is what implements "is this message a new question, or an answer to my own clarification request?" without the UI code needing any separate flag — it just asks the graph directly.

```python
for chunk, metadata in rag_system.agent_graph.stream(stream_input, config=cfg, stream_mode="messages"):
    node = metadata.get("langgraph_node", "")
    if node in ("orchestrator", "fallback_response") and getattr(chunk, "content", None):
        yield chunk.content
```

`stream_mode="messages"` is LangGraph's token-level streaming mode: it yields `(message_chunk, metadata)` pairs as the underlying LLM calls stream tokens, for *every* LLM-calling node in the graph (including `summarize_history` and `rewrite_query`'s internal calls!). The `if node in (...)` filter is essential — without it, the UI would also stream the internal conversation-summarization text and structured-output JSON as if they were part of the visible answer. Filtering to only `orchestrator`/`fallback_response` ensures only genuine final-answer tokens reach `st.write_stream`.

The two fallback branches after the loop handle edge cases: if the graph ended up paused again (a repeated clarification need), surface that question instead of nothing; if nothing streamed at all (e.g. the graph went straight from `orchestrator` to `END` in a way that didn't stream — defensive coding), fetch the final state's last message directly rather than showing a blank bubble.

### `render_sidebar(doc_manager)`

Standard Streamlit file-upload flow: writes uploaded file bytes to a temp directory (`tempfile.mkdtemp()`), calls `doc_manager.add_documents(saved_paths)`, reports added/skipped counts, then `shutil.rmtree` cleans up the temp dir in a `finally` block regardless of success/failure. Also lists currently indexed files and offers a "Clear All Documents" button — a thin UI layer over `DocumentManager` with no business logic of its own.

---

## 9. `app.py` — The Entry Point

```python
@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def get_rag_system():
    rag = RAGSystem()
    rag.initialize()
    return rag

rag_system = get_rag_system()
doc_manager = DocumentManager(rag_system)
```

**Why `@st.cache_resource`?** Streamlit reruns the *entire script top-to-bottom* on every user interaction (every button click, every chat message) — that's Streamlit's execution model. Without caching, every single interaction would reload the embedding model and reconnect to Qdrant, which is slow and wasteful. `st.cache_resource` makes Streamlit run `get_rag_system()` exactly once (across all reruns *and*, notably, across all browser sessions/users hitting the same server process — hence why `RAGSystem.get_config(thread_id)` needs a `thread_id` argument at all: one shared `RAGSystem`/`agent_graph` serves many concurrent conversations, distinguished only by their checkpointer thread ID).

```python
if "thread_id" not in st.session_state:
    st.session_state.thread_id = rag_system.new_thread_id()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
```

This is the complementary half: `st.session_state` is *per-browser-session* (unlike `cache_resource`, which is shared), so each user gets their own `thread_id` and their own locally-displayed `chat_history` list, even though they're all talking to the one cached `RAGSystem`.

The rest is a standard Streamlit chat loop: render past messages, accept new input via `st.chat_input`, append the user's message immediately, then call `st.write_stream(stream_answer(...))` — `st.write_stream` is the Streamlit primitive that consumes a generator/iterator and progressively renders each yielded chunk into the chat bubble as it arrives (this is what makes the answer appear to "type itself" rather than popping in all at once), and returns the fully concatenated string once the generator is exhausted, which then gets appended to `chat_history` for persistence across reruns. A try/except wraps the call so any unhandled backend error becomes a visible `st.error` in the chat rather than crashing the whole page.

The "New Chat" button calls `rag_system.delete_thread(...)` (wiping the old conversation's checkpointed state) then mints a fresh `thread_id` and clears local history, then `st.rerun()` forces Streamlit to restart script execution immediately so the UI reflects the reset state.

---

## 10. Full Request Trace — One Concrete Example

Let's trace a realistic two-turn conversation through every file and function, in order.

### Turn 1 — user asks: *"What are the advantages of using JavaScript?"*

| Step | File / Function | What happens to the data |
|---|---|---|
| 1 | `app.py` | `st.chat_input` captures the text; appended to `chat_history`; `stream_answer(rag_system, thread_id, "What are the advantages...")` called |
| 2 | `ui/streamlit_chat.py: stream_answer` | `get_state(cfg).next` is empty (fresh thread) → builds `stream_input = {"messages": [HumanMessage("What are the advantages...")]}`; calls `agent_graph.stream(...)` |
| 3 | `rag_agent/graph.py` START edge | Enters `summarize_history` |
| 4 | `nodes.py: summarize_history` | `messages` has only 1 message → nothing to summarize/trim; resets counters to 0; returns `{tool_call_count:0, iteration_count:0, retrieval_keys:[], retrieved_contexts:[]}` |
| 5 | `nodes.py: rewrite_query` | No `pendingQuery`. Calls `llm.with_structured_output(QueryAnalysis)` with the raw question. Model returns `is_clear=True, questions=["What are the advantages of using JavaScript on a web page?"]` (a standalone named topic → clear per the prompt's rule). Returns `questionIsClear=True, question="What are the advantages of using JavaScript on a web page?"` |
| 6 | `edges.py: route_after_rewrite` | `questionIsClear=True` → routes to `orchestrator` |
| 7 | `nodes.py: orchestrator` (1st call) | `agent_messages` empty → builds forced-search `HumanMessage`s, calls `llm_with_tools.invoke(...)`. Model responds with a **tool call**: `search_chunks(query="advantages of JavaScript")`. `tool_call_count=1, iteration_count=1` |
| 8 | `edges.py: route_after_orchestrator_call` | `tool_calls` present, `iteration=1 < 10`, `tool_count=1 ≤ 8` → routes to `tools` |
| 9 | `rag_agent/tools.py: ToolFactory._search_chunks` (via `ToolNode`) | `collection.similarity_search("advantages of JavaScript", k=7, score_threshold=0.4)` hits Qdrant, hybrid dense+sparse search over `javascript_tutorial.pdf` chunks. Returns e.g. 3 chunks above threshold, formatted as `File Name: javascript_tutorial.pdf\nSection: ... > Advantages\nContent: "Less server interaction..."` joined by `CHUNK_SEPARATOR`, wrapped as a `ToolMessage` appended to `agent_messages` |
| 10 | `nodes.py: track_retrieval` | Extracts `"advantages of JavaScript"` into `retrieval_keys`; splits the tool message on `CHUNK_SEPARATOR` into 3 individual chunk strings, dedups into `retrieved_contexts` |
| 11 | `nodes.py: orchestrator` (2nd call) | Re-invoked over the full `agent_messages` scratchpad (system prompt + "already executed: advantages of JavaScript" reminder + question + tool result). Model decides evidence is sufficient → responds with **plain text, no tool calls**: *"The tutorial lists four main advantages: less server interaction, immediate feedback..., Sources:\n- javascript_tutorial.pdf"*. `updates["messages"] = [AIMessage(content=...)]` |
| 12 | `edges.py: route_after_orchestrator_call` | No tool calls → routes to `__end__` |
| 13 | `ui/streamlit_chat.py: stream_answer` | While streaming, tokens from step 11's `orchestrator` call (only, filtered by `langgraph_node`) are yielded progressively → `st.write_stream` renders them live in the chat bubble |
| 14 | `app.py` | Full returned string appended to `st.session_state.chat_history` as the assistant turn |

### Turn 2 — user asks (a follow-up, ambiguous): *"What about its limitations?"*

| Step | File / Function | What happens |
|---|---|---|
| 1 | `stream_answer` | Thread not paused → fresh input `{"messages": [HumanMessage("What about its limitations?")]}` |
| 2 | `summarize_history` | Now `messages` has 3 plain entries (turn-1 user, turn-1 assistant, turn-2 user); `keep_count = 4-1 = 3` so nothing yet needs summarizing (still under the keep threshold) — just resets counters |
| 3 | `rewrite_query` | "its" is an unresolved pronoun reference per the prompt's Clarification Boundary → but the recent conversation (turn 1's Q&A about JavaScript) is included in context, so the model resolves "its" = JavaScript and returns `is_clear=True, questions=["What are the limitations of JavaScript?"]` (this specific example resolves cleanly because context was available — if turn 1 hadn't happened, this same input would trip `is_clear=False` and route to clarification instead) |
| 4→ | *(same orchestrator/tools/track_retrieval loop as Turn 1, now searching for "limitations of JavaScript")* | Retrieves the "full-fledged programming language... does not allow reading/writing files... no multithreading" chunk, answers, cites `javascript_tutorial.pdf` again |

### A branch that *would* trigger clarification (hypothetical Turn 2': *"what about the other one?"* with no prior context)

`rewrite_query` → model can't resolve "the other one" → returns `is_clear=False, clarification_needed="..."` → `route_after_rewrite` → `request_clarification` → **graph pauses** (`interrupt_before`) → `stream_answer` sees `current_state.next` is non-empty on the *next* call, so instead of treating the user's next message as a new question, it's injected via `update_state` as the clarification answer and the graph resumes from `rewrite_query` with `pendingQuery`/`pendingClarifications` populated.

---

## 11. Glossary

- **RAG (Retrieval-Augmented Generation)** — answering questions by first retrieving relevant text from an external knowledge source and feeding it to an LLM as context, instead of relying solely on the model's trained-in knowledge.
- **Agentic RAG** — RAG where the LLM itself controls the retrieval process (deciding whether/what/how many times to search) rather than following one fixed retrieve-then-generate step.
- **Embedding** — a vector (list of numbers) representing the meaning of a piece of text, produced by a trained model, such that semantically similar texts produce nearby vectors.
- **Vector similarity search** — finding the stored vectors closest to a query's vector (usually via cosine similarity), used to find the most semantically relevant chunks.
- **Dense vs. sparse retrieval** — dense = neural embedding-based semantic search; sparse = keyword/statistical search (e.g., BM25). **Hybrid search** combines both.
- **Chunking** — splitting long documents into smaller pieces before embedding/indexing, since retrieval works on small units and context windows are finite.
- **Vector database** — a database (here, Qdrant) optimized for storing vectors and running fast similarity search over millions of them.
- **LangGraph** — a library for building applications as explicit state machines (graphs of nodes and edges) with built-in state persistence and pausing, well suited to agent loops.
- **State graph / node / edge** — the graph is the whole computation; a node is one unit of work; an edge determines what runs next (fixed or conditional on the current state).
- **Reducer** — a function that defines how a node's partial state update is merged into the existing state for a given field (e.g., append instead of overwrite for message lists).
- **Checkpointing** — automatically persisting the graph's state after each step, keyed by a thread/session ID, enabling multi-turn memory and resumability.
- **Interrupt / human-in-the-loop** — pausing graph execution before a node to let an external actor (a human, or another system) inspect or modify state before continuing.
- **Tool calling / function calling** — an LLM output mode where, instead of (or alongside) text, the model returns a structured request to invoke a named function with specific arguments; the calling code executes it and feeds the result back.
- **ReAct pattern** — an agent loop of Reason → Act (call a tool) → Observe (read the result) → repeat, used to let a model iteratively gather evidence.
- **Structured output** — forcing an LLM's response to conform to a defined schema (e.g., a Pydantic model), rather than free text, so downstream code can reliably parse it.
- **RAGAS** — a library that uses LLM-as-judge scoring to evaluate RAG system outputs across dimensions like faithfulness, relevance, and retrieval quality.
- **Context precision/recall** — precision = fraction of retrieved evidence that was actually relevant; recall = fraction of needed evidence that was actually retrieved.
- **Groundedness / faithfulness** — whether a generated answer's claims are actually supported by the retrieved context, versus hallucinated.
- **LLM-as-judge** — using a (typically separate) LLM to score or evaluate the output of another LLM, standing in for a human grader.

---

## 12. Where to Dig In Hands-On

Ranked by how much you'll learn relative to effort:

1. **Turn on `EXECUTION_LOGGING_ENABLED = True` in `config.py` and run a few chat turns from the terminal (not the Streamlit UI — use a small test script calling `rag_system.agent_graph.invoke(...)` directly).** You'll see every node's input/output state printed, which makes the abstract graph diagram in this doc concrete — watch `tool_call_count`/`iteration_count` actually increment, watch `agent_messages` grow.
2. **Change `RETRIEVAL_SCORE_THRESHOLD` in `config.py` from 0.4 to something much higher (e.g. 0.7) and ask a question you know the answer to.** You'll likely see `NO_RELEVANT_CHUNKS` come back and trigger a second, differently-worded search — a direct look at the "try again with a simpler query" instruction in the orchestrator prompt actually kicking in.
3. **Trigger the clarification interrupt on purpose** — start a fresh chat and ask something with an unresolved pronoun and no prior context (e.g. "what does it say about that?"). Then read `stream_answer` and `nodes.py: rewrite_query`/`request_clarification` side by side while you do it, to see the pause/resume mechanics live.
4. **Lower `MAX_TOOL_CALLS` to 1 in `config.py`** and ask a multi-part question. You'll force `fallback_response` to trigger almost immediately — a fast way to observe the "safety valve" path that's otherwise rare to hit naturally.
5. **Run `python -m eval.run_ragas_eval`** and open `eval/ragas_evaluation_results.csv`. Find the lowest-scoring row on `context_recall` specifically, then manually try that exact question in the chat UI with `EXECUTION_LOGGING_ENABLED=True` to see exactly what got retrieved (or didn't) — this connects the abstract eval metrics back to concrete retrieval behavior.
6. **Add a print/log to `_retrieval_contexts` in `nodes.py`** to see the raw chunk text as the agent sees it — this demystifies how much (or how little) context the LLM is actually working with per answer, versus how confident/detailed its answers sound.
