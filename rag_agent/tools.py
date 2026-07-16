from langchain_core.tools import tool
import config
from core.execution_logger import log_error, log_tool_end, log_tool_start


class ToolFactory:

    def __init__(self, collection):
        self.collection = collection

    def _search_chunks(self, query: str, limit: int = config.DEFAULT_RETRIEVAL_K) -> str:
        """Search document chunks for evidence related to the user question.

        Each result includes the source file name, its H1/H2/H3 header path,
        and the chunk text. Call this again with a different, simpler query
        if the first results are not useful.

        Args:
            query: Focused search query with concrete keywords from the question.
            limit: Maximum number of chunks to return.
        """
        log_tool_start("search_chunks", {"query": query, "limit": limit})
        try:
            results = self.collection.similarity_search(
                query,
                k=limit,
                score_threshold=config.RETRIEVAL_SCORE_THRESHOLD,
            )
            if not results:
                output = "NO_RELEVANT_CHUNKS"
                log_tool_end("search_chunks", output)
                return output

            def _header_path(doc):
                headers = [doc.metadata.get(h) for h in ("h1", "h2", "h3")]
                return " > ".join(h for h in headers if h) or "(root)"

            output = config.CHUNK_SEPARATOR.join([
                f"File Name: {doc.metadata.get('source', '')}\n"
                f"Section: {_header_path(doc)}\n"
                f"Content: {doc.page_content.strip()}"
                for doc in results
            ])
            log_tool_end("search_chunks", output)
            return output

        except Exception as e:
            log_error("search_chunks", e)
            output = f"RETRIEVAL_ERROR: {str(e)}"
            log_tool_end("search_chunks", output)
            return output

    def create_tools(self) -> list:
        """Create and return the list of tools."""
        return [tool("search_chunks")(self._search_chunks)]
